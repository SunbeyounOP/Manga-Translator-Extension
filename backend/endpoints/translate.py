"""FastAPI translation endpoints."""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException

from models.schemas import (
    TranslateBatchItem,
    TranslateBatchItemResponse,
    TranslateBatchRequest,
    TranslateBatchResponse,
    TranslateRequest,
    TranslateResponse,
)
from pipeline.wrapper import (
    _build_config,
    _get_device,
    image_to_base64_raw,
    local_mode_enabled,
    translate_image_base64,
)
from config import settings
from core.services import local_mt

router = APIRouter(prefix="", tags=["translate"])

BACKEND_VERSION = "1.0.0"

# Thread pool for batch processing
_executor = ThreadPoolExecutor(max_workers=4)

# Runtime counters shown by /status.
_STARTED_AT = time.time()
_stats_lock = threading.Lock()
_stats = {
    "in_flight": 0,
    "completed": 0,
    "failed": 0,
    "last_page_seconds": None,
    "last_page_provider": None,
    "last_page_at": None,
    "last_error": None,
    "last_error_at": None,
}


@contextmanager
def _track_request(provider: str):
    """Count a page translation for /status (in flight, timings, last error)."""
    start = time.time()
    with _stats_lock:
        _stats["in_flight"] += 1
    try:
        yield
    except Exception as e:
        with _stats_lock:
            _stats["failed"] += 1
            _stats["last_error"] = f"[{provider}] {e}"
            _stats["last_error_at"] = time.time()
        raise
    else:
        with _stats_lock:
            _stats["completed"] += 1
            _stats["last_page_seconds"] = round(time.time() - start, 2)
            _stats["last_page_provider"] = provider
            _stats["last_page_at"] = time.time()
    finally:
        with _stats_lock:
            _stats["in_flight"] -= 1


def _available_providers() -> list[str]:
    providers = []
    if settings.mode in ("api", "both"):
        providers += [
            "Google",
            "OpenAI",
            "Anthropic",
            "xAI",
            "DeepSeek",
            "Z.ai",
            "Moonshot AI",
            "OpenRouter",
            "OpenAI-Compatible",
        ]
    if local_mode_enabled():
        providers.append(local_mt.LOCAL_PROVIDER)
    return providers


def _build_bubble_info(bubbles: list[dict]) -> list:
    """Convert bubble dicts to BubbleInfo schema items."""
    from models.schemas import BubbleInfo

    results = []
    for b in bubbles:
        results.append(
            BubbleInfo(
                bbox=b.get("bbox", []),
                confidence=float(b.get("confidence", 0.0)),
                original_text=b.get("ocr_text"),
                translated_text=b.get("translation", ""),
            )
        )
    return results


@router.post("/translate", response_model=TranslateResponse)
async def translate_single(req: TranslateRequest) -> TranslateResponse:
    """Translate a single image.

    Accepts a base64-encoded image and returns the translated image
    plus bubble metadata.
    """
    models_dir = settings.models_dir
    fonts_dir = settings.fonts_base_dir

    try:
        config = _build_config(
            input_language=req.input_language,
            output_language=req.output_language,
            provider=req.provider,
            base_url=req.base_url,
            model_name=req.model_name,
            api_key=req.api_key,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            max_tokens=req.max_tokens,
            translation_mode=req.translation_mode,
            ocr_method=req.ocr_method,
            reasoning_effort=req.reasoning_effort,
            special_instructions=req.special_instructions,
            font_dir=req.font_dir,
            max_font_size=req.max_font_size,
            min_font_size=req.min_font_size,
            supersampling_factor=req.supersampling_factor,
            send_full_page_context=req.send_full_page_context,
            image_detail=req.image_detail,
            outside_text_enabled=req.outside_text_enabled,
            models_dir=models_dir,
            fonts_base_dir=fonts_dir,
            text_color=req.text_color,
            fallback_models=req.fallback_models,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def run():
        with _track_request(req.provider):
            return translate_image_base64(req.image, config)

    try:
        result_image, bubbles, elapsed = await asyncio.to_thread(run)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {e}")

    translated_b64 = image_to_base64_raw(result_image)

    return TranslateResponse(
        translated_image=translated_b64,
        bubbles=_build_bubble_info(bubbles),
        processing_time_seconds=elapsed,
        source_language=req.input_language,
        target_language=req.output_language,
        provider=req.provider,
    )


def _translate_single_item(
    item: TranslateBatchItem, req: TranslateBatchRequest
) -> TranslateBatchItemResponse:
    """Translate one item from a batch request (runs in thread pool)."""
    import time as t

    models_dir = settings.models_dir
    fonts_dir = settings.fonts_base_dir

    item_start = t.time()
    try:
        config = _build_config(
            input_language=req.input_language,
            output_language=req.output_language,
            provider=req.provider,
            base_url=req.base_url,
            model_name=req.model_name,
            api_key=req.api_key,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            max_tokens=req.max_tokens,
            translation_mode=req.translation_mode,
            ocr_method=req.ocr_method,
            reasoning_effort=req.reasoning_effort,
            special_instructions=req.special_instructions,
            font_dir=req.font_dir,
            max_font_size=req.max_font_size,
            min_font_size=req.min_font_size,
            supersampling_factor=req.supersampling_factor,
            send_full_page_context=req.send_full_page_context,
            image_detail=req.image_detail,
            outside_text_enabled=req.outside_text_enabled,
            models_dir=models_dir,
            fonts_base_dir=fonts_dir,
        )

        with _track_request(req.provider):
            result_image, bubbles, _ = translate_image_base64(item.image, config)
        translated_b64 = image_to_base64_raw(result_image)
        return TranslateBatchItemResponse(
            id=item.id,
            translated_image=translated_b64,
            bubbles=_build_bubble_info(bubbles),
            processing_time_seconds=t.time() - item_start,
        )
    except Exception as e:
        return TranslateBatchItemResponse(
            id=item.id,
            translated_image=None,
            bubbles=[],
            error=str(e),
            processing_time_seconds=t.time() - item_start,
        )


@router.post("/translate/batch", response_model=TranslateBatchResponse)
async def translate_batch(req: TranslateBatchRequest) -> TranslateBatchResponse:
    """Translate multiple images concurrently.

    Processes up to 20 images in parallel using a thread pool.
    Returns results in the same order as the input.
    """
    if len(req.images) > 20:
        raise HTTPException(
            status_code=400, detail="Maximum 20 images per batch"
        )

    start = time.time()
    futures = [
        _executor.submit(_translate_single_item, item, req)
        for item in req.images
    ]
    results = [f.result() for f in futures]

    success_count = sum(1 for r in results if r.error is None)
    error_count = len(results) - success_count

    return TranslateBatchResponse(
        results=results,
        total_time_seconds=time.time() - start,
        success_count=success_count,
        error_count=error_count,
    )


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    import torch

    return {
        "status": "ok",
        "version": BACKEND_VERSION,
        "backend_version": BACKEND_VERSION,
        "mode": settings.mode,
        "gpu_available": torch.cuda.is_available(),
        "device": _get_device().type,
        "cuda_available": torch.cuda.is_available(),
    }


@router.get("/status")
async def service_status():
    """What is running: mode, device, loaded models, Ollama, recent requests."""
    from core.ml.model_manager import get_model_manager

    mm = get_model_manager()
    loaded_models = sorted(
        getattr(key, "value", str(key)) for key in list(getattr(mm, "models", {}).keys())
    )
    with _stats_lock:
        stats = dict(_stats)

    status = {
        "status": "ok",
        "version": BACKEND_VERSION,
        "mode": settings.mode,
        "device": _get_device().type,
        "uptime_seconds": round(time.time() - _STARTED_AT),
        "providers": _available_providers(),
        "loaded_models": loaded_models,
        "requests": stats,
        "ollama": None,
    }
    if local_mode_enabled():
        status["ollama"] = await asyncio.to_thread(
            local_mt.ollama_status, settings.ollama_url, settings.local_model
        )
    return status


@router.get("/providers")
async def list_providers():
    """Return the LLM providers this backend's mode allows."""
    providers = _available_providers()
    return {
        "providers": providers,
        "default_provider": providers[0] if providers else None,
        "mode": settings.mode,
        "local_model": settings.local_model if local_mode_enabled() else None,
    }
