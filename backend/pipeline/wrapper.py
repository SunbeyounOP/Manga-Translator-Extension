"""Pipeline wrapper — bridges MangaTranslator core to FastAPI endpoints.

Reuses MangaTranslator's detection/translation/rendering pipeline while
accepting base64 images instead of file paths and returning base64 images
instead of saving to disk.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

from config import settings

from core.config import (
    CleaningConfig,
    DetectionConfig,
    MangaTranslatorConfig,
    OutsideTextConfig,
    PreprocessingConfig,
    RenderingConfig,
    TranslationConfig,
    OutputConfig,
)

from core.ml.model_manager import get_model_manager
from core.services import local_mt
from utils.logging import log_message
from utils.model_metadata import (
    is_gemini_3_model,
    is_gemma_model,
    is_gpt5_chat_variant,
    is_openai_reasoning_model,
    supports_xai_reasoning_parameter,
)

# Serializes the local ML stages (YOLO, cleaning, rendering) across concurrent
# requests: the shared models are not safe to run from several threads at once.
# The lock is released while waiting on the LLM, so requests overlap there.
_LOCAL_STAGE_LOCK = threading.Lock()
_lock_state = threading.local()  # .held is True while this thread owns the lock


def _resolve_reasoning_effort(
    reasoning_effort: str | None, provider: str, model_name: str | None
) -> str | None:
    """Map the extension's 'fast' / 'default' choices to a provider-specific value.

    'default' (or empty) keeps the backend's per-provider default.
    'fast' picks the lowest thinking setting each provider/model accepts; for
    providers or models where that is unclear it also keeps the default.
    Any other value is passed through unchanged.
    """
    if not reasoning_effort or reasoning_effort == "default":
        return None
    if reasoning_effort != "fast":
        return reasoning_effort

    name = (model_name or "").lower()
    if provider == "Google":
        if is_gemma_model(model_name):
            return None
        if is_gemini_3_model(model_name):
            return "low"
        if "gemini-2.5" in name:
            return "none"
        return None
    if provider == "OpenAI":
        if is_openai_reasoning_model(model_name) and not is_gpt5_chat_variant(model_name):
            return "low"
        return None
    if provider == "xAI":
        return "low" if supports_xai_reasoning_parameter(model_name) else None
    if provider in ("Anthropic", "DeepSeek", "Z.ai", "Moonshot AI"):
        return "none"
    return None  # OpenRouter / OpenAI-Compatible: keep default

# Cached device — determined once at module load, reused for all requests
_CACHED_DEVICE: torch.device | None = None


def _normalize_openai_compatible_base_url(base_url: str | None) -> str | None:
    """Normalize OpenAI-compatible base URL to the API root.

    The core endpoint appends /chat/completions, so users may paste either
    https://host/v1 or a full endpoint like https://host/v1/chat/completions.
    """
    if not base_url:
        return None
    normalized = base_url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if normalized.lower().endswith(suffix):
            normalized = normalized[: -len(suffix)].rstrip("/")
    return normalized or None


def _resolve_font_dir(
    fonts_base_dir: Path,
    font_dir: str | None,
    output_language: str,
) -> Path:
    """Resolve a usable font pack directory for rendering."""
    def has_font_files(path: Path) -> bool:
        return path.is_dir() and (any(path.glob("*.ttf")) or any(path.glob("*.otf")))

    language = output_language.strip().lower()
    vietnamese_output = "vietnamese" in language or language in {"vi", "vie"}
    english_output = "english" in language or language in {"en", "eng"}
    cjk_output = (
        "chinese" in language
        or "japanese" in language
        or "korean" in language
        or language in {"zh", "zho", "cn", "ja", "jpn", "ko", "kor"}
    )
    if vietnamese_output or english_output:
        default_font = "Roboto"
    elif cjk_output:
        default_font = "Noto Sans SC"
    else:
        default_font = "Komika Hand"

    preferred = fonts_base_dir / (font_dir or default_font)
    if has_font_files(preferred):
        return preferred

    if vietnamese_output or english_output:
        fallback_names = ("Roboto", "Noto Sans SC", "Komika Hand", "Comicka")
    elif cjk_output:
        fallback_names = ("Noto Sans SC", "Roboto", "Komika Hand", "Comicka")
    else:
        fallback_names = ("Komika Hand", "Comicka", "Roboto", "Noto Sans SC")
    for candidate_name in fallback_names:
        candidate = fonts_base_dir / candidate_name
        if has_font_files(candidate):
            return candidate

    for candidate in fonts_base_dir.iterdir() if fonts_base_dir.exists() else []:
        if has_font_files(candidate):
            return candidate

    return preferred


def _get_device() -> torch.device:
    global _CACHED_DEVICE
    if _CACHED_DEVICE is not None:
        return _CACHED_DEVICE
    if torch.cuda.is_available():
        _CACHED_DEVICE = torch.device("cuda")
    elif torch.backends.mps.is_available():
        _CACHED_DEVICE = torch.device("mps")
    else:
        _CACHED_DEVICE = torch.device("cpu")
    return _CACHED_DEVICE


def local_mode_enabled() -> bool:
    return settings.mode in ("local", "both")


def warmup_models(models_dir: Path, mode: str = "api") -> dict[str, bool]:
    """Pre-load all ML models so the first translate request is fast.

    In local/both mode also loads PaddleOCR-VL (OCR for non-Japanese text).
    Returns a dict mapping model name to load success status.
    """
    results: dict[str, bool] = {}
    try:
        mm = get_model_manager()
        # Pre-load the key models that every translation needs
        loaders = [
            ("yolo_speech_bubble", mm.load_yolo_speech_bubble),
            ("yolo_conjoined_bubble", mm.load_yolo_conjoined_bubble),
            ("upscale_lite", mm.load_upscale_lite),
            ("manga_ocr", mm.get_manga_ocr),
        ]
        if mode in ("local", "both"):
            loaders.append(("paddle_ocr_vl", mm.get_paddle_ocr_vl))
        for name, loader in loaders:
            try:
                loader()
                results[name] = True
            except Exception as e:
                log_message(f"[warmup] {name}: {e}", always_print=True)
                results[name] = False
    except Exception as e:
        log_message(f"[warmup] Model manager init failed: {e}", always_print=True)
    return results


def _build_config(
    input_language: str,
    output_language: str,
    provider: str,
    model_name: str | None,
    api_key: str | None,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int | None,
    translation_mode: str,
    ocr_method: str,
    reasoning_effort: str | None,
    special_instructions: str | None,
    font_dir: str | None,
    max_font_size: int,
    min_font_size: int,
    supersampling_factor: int,
    send_full_page_context: bool,
    image_detail: str,
    outside_text_enabled: bool,
    models_dir: Path,
    fonts_base_dir: Path,
    base_url: str | None = None,
    text_color: str | None = None,
    fallback_models: list[str] | None = None,
) -> MangaTranslatorConfig:
    """Build a MangaTranslatorConfig from request parameters."""

    if provider == local_mt.LOCAL_PROVIDER:
        if not local_mode_enabled():
            raise ValueError(
                "Provider 'Local' is not available: the backend runs in API mode. "
                "Restart it with ./start-backend.sh --mode local (or both)."
            )
        # The text step runs OCR + the Ollama translation model locally (see local_mt): no
        # API key, no page-context image, and the LLM OCR path is never used.
        # The extension keeps its API model name when switching to Local:
        # always use the model the backend was started with.
        model_name = None
        api_key = None
        send_full_page_context = False
        ocr_method = "local"
        fallback_models = None

    normalized_base_url = _normalize_openai_compatible_base_url(base_url)
    if provider == "OpenAI-Compatible":
        if not normalized_base_url:
            raise ValueError("OpenAI-Compatible Base URL is required.")
        if not model_name:
            raise ValueError("OpenAI-Compatible model name is required.")
        base_url = normalized_base_url

    # Build API key map — the config expects all keys
    all_keys = {}
    if api_key:
        all_keys[provider] = api_key

    detection = DetectionConfig(
        confidence=0.35,
        conjoined_confidence=0.25,
        panel_confidence=0.15,
        seg_model="yolo",
        bubble_detector_model="yolo_1",
        conjoined_detection=True,
        use_panel_sorting=True,
    )

    cleaning = CleaningConfig(
        thresholding_value=200,
        use_otsu_threshold=False,
        roi_shrink_px=5,
        inpaint_colored_bubbles=False,
    )

    translation = TranslationConfig(
        provider=provider,
        model_name=model_name or _get_default_model(provider),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        input_language=input_language,
        output_language=output_language,
        # Chinese manhua read left-to-right; Japanese manga and Auto keep rtl.
        reading_direction="ltr" if input_language == "Chinese" else "rtl",
        translation_mode=translation_mode,
        reasoning_effort=_resolve_reasoning_effort(
            reasoning_effort, provider, model_name or _get_default_model(provider)
        ),
        special_instructions=special_instructions,
        ocr_method=ocr_method,
        send_full_page_context=send_full_page_context,
        whiteout_conjoined_bubbles=True,
        upscale_method="lanczos",
        bubble_min_side_pixels=96,
        context_image_max_side_pixels=1536,
        media_resolution="high",
        media_resolution_bubbles="high",
        media_resolution_context="high",
        image_detail="high" if image_detail == "auto" else image_detail,
        enable_web_search=False,
        enable_code_execution=False,
    )

    # Inject API keys into the config's internal env map
    # Override OpenAI-Compatible URL if provided (e.g. from extension settings)
    if base_url:
        translation.openai_compatible_url = base_url
    if api_key:
        translation.openai_compatible_api_key = api_key

    _inject_api_keys(translation, provider, api_key)

    translation.requested_reasoning_effort = reasoning_effort
    translation.fallback_models = _clean_fallback_models(
        fallback_models, translation.model_name
    )

    rendering = RenderingConfig(
        text_color_override=_parse_text_color(text_color),
        font_dir=str(_resolve_font_dir(fonts_base_dir, font_dir, output_language)),
        max_font_size=max_font_size,
        min_font_size=min_font_size,
        line_spacing_mult=1.0,
        use_subpixel_rendering=True,
        font_hinting="none",
        use_ligatures=False,
        supersampling_factor=supersampling_factor,
        hyphenate_before_scaling=True,
        hyphen_penalty=1000.0,
        hyphenation_min_word_length=8,
        badness_exponent=3.0,
        padding_pixels=5.0,
        detach_trailing_ellipsis=True,
    )

    output = OutputConfig(
        output_format="png",
        jpeg_quality=95,
        png_compression=2,
        upscale_final_image=False,
        image_upscale_factor=2.0,
    )

    outside_text = OutsideTextConfig(
        enabled=outside_text_enabled,
        inpainting_method="auto",
        osb_confidence=0.45,
        osb_outline_width=0.0,
        osb_text_background_enabled=False,
        enable_page_number_filtering=True,
    )

    preprocessing = PreprocessingConfig(enabled=False)

    target_device = _get_device()

    config = MangaTranslatorConfig(
        yolo_model_path=str(models_dir / "yolo" / "yolov8m_seg-speech-bubble.pt"),
        verbose=False,
        device=target_device,
        detection=detection,
        cleaning=cleaning,
        translation=translation,
        rendering=rendering,
        output=output,
        outside_text=outside_text,
        preprocessing=preprocessing,
    )

    config.__post_init__()
    return config


def _inject_api_keys(translation: TranslationConfig, provider: str, api_key: str | None) -> None:
    """Inject the provided API key into the appropriate TranslationConfig field."""
    key = api_key or ""
    mapping = {
        "Google": "google_api_key",
        "OpenAI": "openai_api_key",
        "Anthropic": "anthropic_api_key",
        "xAI": "xai_api_key",
        "DeepSeek": "deepseek_api_key",
        "Z.ai": "zai_api_key",
        "Moonshot AI": "moonshot_api_key",
        "OpenRouter": "openrouter_api_key",
        "OpenAI-Compatible": "openai_compatible_api_key",
    }
    attr = mapping.get(provider)
    if attr and hasattr(translation, attr):
        setattr(translation, attr, key)


def _get_default_model(provider: str) -> str:
    defaults = {
        "Google": "gemini-3.1-flash-lite-preview",
        "OpenAI": "gpt-5.4-nano-2026-03-17",
        "Anthropic": "claude-sonnet-4-6",
        "xAI": "grok-4.3",
        "DeepSeek": "deepseek-v4-flash",
        "Z.ai": "glm-5v-turbo",
        "Moonshot AI": "kimi-k2.6",
        "OpenRouter": "google/gemini-3.1-flash-lite-preview",
        "OpenAI-Compatible": "default",
        local_mt.LOCAL_PROVIDER: settings.local_model,
    }
    return defaults.get(provider, "gemini-3.1-flash-lite-preview")


def base64_to_image(data: str) -> Image.Image:
    """Decode a base64 string to a PIL Image."""
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw))


def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image to a base64 string."""
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        if image.mode in ("RGBA", "LA", "P"):
            rgb = Image.new("RGB", image.size, (255, 255, 255))
            if image.mode == "P":
                image = image.convert("RGBA")
            if image.mode in ("RGBA", "LA"):
                rgb.paste(image, mask=image.split()[-1])
                image = rgb
        image.save(buf, format="JPEG", quality=95)
        mime = "image/jpeg"
    else:
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA")
        image.save(buf, format="PNG", optimize=False)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def image_to_base64_raw(image: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image to raw base64 (no data URL prefix)."""
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        if image.mode in ("RGBA", "LA", "P"):
            rgb = Image.new("RGB", image.size, (255, 255, 255))
            if image.mode == "P":
                image = image.convert("RGBA")
            if image.mode in ("RGBA", "LA"):
                rgb.paste(image, mask=image.split()[-1])
                image = rgb
        image.save(buf, format="JPEG", quality=95)
    else:
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA")
        image.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_text_color(value: str | None) -> tuple[int, int, int] | None:
    """Parse '#rrggbb' into an RGB tuple; 'auto', empty or invalid -> None (automatic)."""
    if not value:
        return None
    value = value.strip().lstrip("#")
    if len(value) != 6:
        return None
    try:
        return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    except ValueError:
        return None


MAX_FALLBACK_MODELS = 2  # main model + 2 fallbacks = 3 models in rotation


def _clean_fallback_models(models: list[str] | None, main_model: str | None) -> list[str]:
    """Strip blanks and duplicates (including the main model); keep at most 2."""
    seen = {(main_model or "").strip()}
    cleaned: list[str] = []
    for name in models or []:
        name = (name or "").strip()
        if name and name not in seen:
            seen.add(name)
            cleaned.append(name)
    return cleaned[:MAX_FALLBACK_MODELS]


# Models that recently ran out of quota: (provider, model) -> time.monotonic()
# when they may be tried first again. Skipping them avoids paying the
# provider's 429 retry backoff on every page.
QUOTA_COOLDOWN_SECONDS = 300
_quota_cooldown: dict[tuple[str, str], float] = {}
_quota_cooldown_lock = threading.Lock()
_QUOTA_ERROR_TOKENS = (
    "429",
    "rate limit",
    "rate-limit",
    "rate_limit",
    "quota",
    "resource_exhausted",
)


def _is_quota_error(error: Exception) -> bool:
    text = str(error).lower()
    return any(token in text for token in _QUOTA_ERROR_TOKENS)


def _models_in_try_order(provider: str, models: list[str]) -> list[str]:
    """Models not cooling down first (in configured order), then cooling ones."""
    now = time.monotonic()
    with _quota_cooldown_lock:
        cooling = {m for m in models if _quota_cooldown.get((provider, m), 0.0) > now}
    return [m for m in models if m not in cooling] + [m for m in models if m in cooling]


def _call_with_model_fallback(original, *args, **kwargs):
    """Call the LLM, switching to the next fallback model on quota/rate-limit errors."""
    translation_config = kwargs.get("config")
    fallbacks = getattr(translation_config, "fallback_models", None)
    if translation_config is None or not fallbacks:
        return original(*args, **kwargs)

    provider = translation_config.provider
    models = _models_in_try_order(provider, [translation_config.model_name, *fallbacks])
    last_error: Exception | None = None
    for index, model in enumerate(models):
        model_config = dataclasses.replace(
            translation_config,
            model_name=model,
            reasoning_effort=_resolve_reasoning_effort(
                translation_config.requested_reasoning_effort, provider, model
            ),
        )
        try:
            result = original(*args, **{**kwargs, "config": model_config})
        except Exception as e:  # noqa: BLE001 - re-raised unless it is a quota error
            if not _is_quota_error(e):
                raise
            last_error = e
            with _quota_cooldown_lock:
                _quota_cooldown[(provider, model)] = (
                    time.monotonic() + QUOTA_COOLDOWN_SECONDS
                )
            remaining = models[index + 1:]
            log_message(
                f"Model '{model}' hit quota/rate limit"
                + (f"; switching to '{remaining[0]}'" if remaining else "; no fallback left"),
                always_print=True,
            )
            continue
        if model != translation_config.model_name:
            log_message(f"Translated with fallback model '{model}'", always_print=True)
        return result
    raise last_error  # every model hit quota


def _call_local(
    config,
    images_b64,
    bubble_metadata,
    ocr_texts_output=None,
    debug=False,
    **_unused,
) -> list[str]:
    """Provider 'Local': OCR on the GPU under the lock, then Ollama without it."""
    texts, languages = local_mt.run_local_ocr(config, images_b64, bubble_metadata, debug)
    if ocr_texts_output is not None:
        ocr_texts_output.extend(texts)

    held = getattr(_lock_state, "held", False)
    if held:
        _lock_state.held = False
        _LOCAL_STAGE_LOCK.release()
    try:
        return local_mt.translate_texts(
            config, texts, languages, settings.ollama_url, debug
        )
    finally:
        if held:
            _LOCAL_STAGE_LOCK.acquire()
            _lock_state.held = True


def _install_llm_lock_release(core_pipeline) -> None:
    """Wrap the pipeline's LLM call so it runs without holding _LOCAL_STAGE_LOCK."""
    original = core_pipeline.call_translation_api_batch
    if getattr(original, "_releases_local_lock", False):
        return

    def call_without_lock(*args, **kwargs):
        if getattr(kwargs.get("config"), "provider", None) == local_mt.LOCAL_PROVIDER:
            return _call_local(**kwargs)
        if not getattr(_lock_state, "held", False):
            return _call_with_model_fallback(original, *args, **kwargs)
        _lock_state.held = False
        _LOCAL_STAGE_LOCK.release()
        try:
            return _call_with_model_fallback(original, *args, **kwargs)
        finally:
            _LOCAL_STAGE_LOCK.acquire()
            _lock_state.held = True

    call_without_lock._releases_local_lock = True
    core_pipeline.call_translation_api_batch = call_without_lock


def translate_image_base64(
    image_b64: str,
    config: MangaTranslatorConfig,
) -> tuple[Image.Image, list[dict[str, Any]], float]:
    """Translate a base64-encoded image using MangaTranslator pipeline.

    Args:
        image_b64: Raw base64 image string (no data URL prefix)
        config: MangaTranslatorConfig with all settings

    Returns:
        Tuple of (translated PIL Image, bubble info list, processing time in seconds)
    """
    start = time.time()

    # Decode image
    pil_image = base64_to_image(image_b64)

    # Create a temporary file path for the pipeline (it expects a path)
    tmp_input = io.BytesIO()
    pil_image.save(tmp_input, format="PNG")
    tmp_input.seek(0)
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_in:
        tmp_in.write(tmp_input.read())
        tmp_in_path = Path(tmp_in.name)

    bubbles_info: list[dict[str, Any]] = []
    translated_image: Image.Image = pil_image

    try:
        # Import pipeline late to avoid circular imports at module level
        import core.pipeline as core_pipeline

        _install_llm_lock_release(core_pipeline)

        # No output_path: the caller encodes the returned image itself, so
        # compressing and writing a temp file here would be wasted work.
        with _LOCAL_STAGE_LOCK:
            _lock_state.held = True
            try:
                result = core_pipeline.translate_and_render(
                    image_path=tmp_in_path,
                    config=config,
                )
            finally:
                _lock_state.held = False

        if isinstance(result, Image.Image):
            translated_image = result
        else:
            translated_image = pil_image  # fallback

        # Note: bubble_info (OCR+translation text) is returned through
        # the ocr_texts_out mechanism in translate_and_render, but since
        # we don't need per-bubble text here we skip capturing it.
        # If needed, pass ocr_texts_out=[] to capture.

    except Exception as e:
        log_message(f"Translation pipeline error: {e}", always_print=True)
        raise RuntimeError(str(e)) from e
    finally:
        # Cleanup temp files
        try:
            tmp_in_path.unlink(missing_ok=True)
        except Exception:
            pass

    elapsed = time.time() - start
    return translated_image, bubbles_info, elapsed
