"""Local translation: on-device OCR + a translation model (Hy-MT3 / Hy-MT2 / TranslateGemma) served by Ollama.

Used when the request's provider is "Local". The pipeline still detects,
cleans and renders bubbles as usual; only the text step differs:

1. OCR each crop on this machine (manga-ocr for Japanese, PaddleOCR-VL for the
   rest). This runs on the shared GPU, so the caller keeps the local-stage lock.
2. Translate each text separately with the translation model through Ollama's raw
   /api/generate endpoint, several bubbles in parallel. No GPU work happens in
   this process, so the caller releases the lock meanwhile.
"""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from utils.exceptions import TranslationError
from utils.logging import log_message

LOCAL_PROVIDER = "Local"
OCR_FAILED = "[OCR FAILED]"

# Matches OLLAMA_NUM_PARALLEL in start-backend.sh: Ollama runs this many
# generations at once; more requests would only queue there.
PARALLEL_REQUESTS = 4
REQUEST_TIMEOUT_SECONDS = 120
KEEP_ALIVE = "30m"
# Context per parallel slot. A bubble prompt is well under 300 tokens and the
# reply is capped at 512, so 1024 is plenty; Ollama's default (4096 x 4 slots)
# reserves ~2 GB of KV cache for the 7B model. start-backend.sh preloads the
# model with the same value: a different num_ctx would make Ollama reload it.
NUM_CTX = 1024

LANGUAGE_CODES = {
    "Japanese": "ja",
    "Chinese": "zh",
    "Korean": "ko",
    "English": "en",
    "Vietnamese": "vi",
}
LANGUAGE_NAMES = {code: name for name, code in LANGUAGE_CODES.items()}

_KANA = re.compile(r"[぀-ヿㇰ-ㇿｦ-ﾟ]")
_HANGUL = re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")
_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_LATIN = re.compile(r"[A-Za-z]")
_VIETNAMESE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ"
    r"àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
    r"ÀÁẢÃẠẰẮẲẴẶẦẤẨẪẬÈÉẺẼẸỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌỒỐỔỖỘỜỚỞỠỢÙÚỦŨỤỪỨỬỮỰỲÝỶỸỴ]"
)
# A space the OCR left between two CJK characters (not Hangul, which uses spaces).
_CJK_GAP = re.compile(
    r"(?<=[　-ヿ㐀-䶿一-鿿＀-￯])\s+"
    r"(?=[　-ヿ㐀-䶿一-鿿＀-￯])"
)
_PUNCT_MAP = str.maketrans(
    {
        "！": "!",
        "？": "?",
        "，": ",",
        "、": ",",
        "。": ".",
        "．": ".",
        "・": ".",
        "…": "...",
        "‥": "..",
        "～": "~",
        "〜": "~",
        "ー": "-",
        "－": "-",
        "：": ":",
        "；": ";",
    }
)
_QUOTE_PAIRS = {'"': '"', "“": "”", "'": "'", "‘": "’", "「": "」", "『": "』", "«": "»"}


class _LocalCallError(Exception):
    """One bubble's request failed (timeout, bad response); others may still succeed."""


def detect_language(text: str) -> Optional[str]:
    """Guess a language code from the script the text is written in."""
    if _KANA.search(text):
        return "ja"
    if _HANGUL.search(text):
        return "ko"
    if _HAN.search(text):
        return "zh"
    if _VIETNAMESE.search(text):
        return "vi"
    if _LATIN.search(text):
        return "en"
    return None


def _has_letters(text: str) -> bool:
    return any(unicodedata.category(ch).startswith(("L", "N")) for ch in text)


def _normalize_punctuation(text: str) -> str:
    """Render-friendly version of a punctuation-only bubble ('．．．' -> '...')."""
    return re.sub(r"\s+", "", text.translate(_PUNCT_MAP))


def _clean_ocr_text(text: str) -> str:
    if not text or text == OCR_FAILED:
        return OCR_FAILED
    text = " ".join(text.split())
    text = _CJK_GAP.sub("", text)
    return text or OCR_FAILED


# --- OCR -------------------------------------------------------------------


def run_local_ocr(
    config: Any,
    images_b64: List[str],
    bubble_metadata: List[Dict[str, Any]],
    debug: bool = False,
) -> Tuple[List[str], List[Optional[str]]]:
    """OCR every crop on this machine. Returns (texts, per-text language codes).

    Uses the GPU: call it while holding the local-stage lock.
    """
    # Imported here: they pull in torch/transformers helpers the module-level
    # import of this file (e.g. for /status) does not need.
    from core.services.translation import _perform_manga_ocr, _perform_paddle_ocr_vl

    source = LANGUAGE_CODES.get(config.input_language)  # None for "Auto"
    if source == "ja":
        texts = _perform_manga_ocr(images_b64, bubble_metadata, debug)
    else:
        texts = _perform_paddle_ocr_vl(images_b64, bubble_metadata, debug)
    texts = [_clean_ocr_text(t) for t in texts]

    if source is not None:
        return texts, [source] * len(texts)

    languages = [detect_language(t) if t != OCR_FAILED else None for t in texts]
    # PaddleOCR reads Japanese less reliably than manga-ocr: re-read those crops.
    ja_indexes = [i for i, lang in enumerate(languages) if lang == "ja"]
    if ja_indexes:
        reread = _perform_manga_ocr(
            [images_b64[i] for i in ja_indexes],
            [bubble_metadata[i] for i in ja_indexes],
            debug,
        )
        for i, text in zip(ja_indexes, reread):
            text = _clean_ocr_text(text)
            if text != OCR_FAILED:
                texts[i] = text
    return texts, languages


# --- Translation -----------------------------------------------------------


# Target language names for Hy-MT's Chinese prompt (used when the source is Chinese).
_CHINESE_LANGUAGE_NAMES = {"vi": "越南语", "en": "英语", "ja": "日语", "ko": "韩语", "zh": "中文"}
_HY_STOP = "<｜hy_place▁holder▁no▁2｜>"
# The 7B models (Hunyuan-7B base) use a different chat template than the 1.8B ones.
_HY_7B_STOPS = ["<|eos|>", "<|endoftext|>"]
_HY_7B_PATTERN = re.compile(r"hy-mt[\d.]*-7b", re.IGNORECASE)


def _is_hy_mt(model: str) -> bool:
    """Tencent Hy-MT / HY-MT translation models (any size or quantization)."""
    return "hy-mt" in model.lower()


def _is_hy_mt_7b(model: str) -> bool:
    return bool(_HY_7B_PATTERN.search(model))


def _build_hy_mt_prompt(text: str, source: str, target: str, model: str = "") -> str:
    """Hy-MT's recommended translate prompt in its chat template (sent with raw=true).

    The model card asks for the Chinese prompt when Chinese is involved and the
    English one otherwise. Ollama's auto-converted template for this model is
    broken, so the template is written out here.
    """
    if source == "zh":
        prompt = (
            f"将以下文本翻译为{_CHINESE_LANGUAGE_NAMES[target]}，"
            f"注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
        )
    else:
        prompt = (
            f"Translate the following text into {LANGUAGE_NAMES[target]}. Note that you "
            f"should only output the translated result without any additional "
            f"explanation:\n\n{text}"
        )
    if _is_hy_mt_7b(model):
        return f"<|startoftext|>{prompt}<|extra_0|>"
    return f"<｜hy_begin▁of▁sentence｜><｜hy_User｜>{prompt}<｜hy_Assistant｜>"


def _build_request(text: str, source: str, target: str, model: str) -> Tuple[str, Dict[str, Any]]:
    """The raw prompt and generation options for the model family in use."""
    options: Dict[str, Any] = {"temperature": 0, "num_ctx": NUM_CTX}
    if _is_hy_mt(model):
        stops = _HY_7B_STOPS if _is_hy_mt_7b(model) else [_HY_STOP]
        options.update(stop=stops, repeat_penalty=1.05)
        return _build_hy_mt_prompt(text, source, target, model), options
    options.update(stop=["<end_of_turn>"])
    return _build_translategemma_prompt(text, source, target), options


def _build_translategemma_prompt(text: str, source: str, target: str) -> str:
    """TranslateGemma's chat template, written out (sent with raw=true)."""
    src_name, tgt_name = LANGUAGE_NAMES[source], LANGUAGE_NAMES[target]
    prompt = (
        f"You are a professional {src_name} ({source}) to {tgt_name} ({target}) translator. "
        f"Your goal is to accurately convey the meaning and nuances of the original "
        f"{src_name} text while adhering to {tgt_name} grammar, vocabulary, and cultural "
        f"sensitivities.\n"
        f"Produce only the {tgt_name} translation, without any additional explanations "
        f"or commentary. Please translate the following {src_name} text into {tgt_name}:"
        f"\n\n\n{text}"
    )
    return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def _post_json(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    request = urllib.request.Request(
        url,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _clean_translation(output: str, source_text: str) -> str:
    for token in ("<end_of_turn>", _HY_STOP, *_HY_7B_STOPS):
        output = output.replace(token, "")
    text = " ".join(output.split())
    # Strip quotes the model wrapped around the whole answer.
    while len(text) >= 2 and _QUOTE_PAIRS.get(text[0]) == text[-1]:
        inner = text[1:-1]
        # Keep them if the source was quoted too, or if they are two separate
        # quoted parts ('"A" and "B"') rather than one pair around everything.
        if source_text[:1] == text[0] or text[0] in inner or text[-1] in inner:
            break
        text = inner.strip()
    return text


def _ollama_error_message(error: Exception, ollama_url: str, model: str) -> Optional[str]:
    """A message for errors that affect every bubble (Ollama down, model missing)."""
    if isinstance(error, urllib.error.HTTPError):
        try:
            detail = json.loads(error.read().decode("utf-8", "replace")).get("error", "")
        except Exception:  # noqa: BLE001 - best-effort detail
            detail = ""
        if error.code == 404 or "not found" in detail.lower():
            return (
                f"Local API failed: model '{model}' is not installed in Ollama. "
                f"Install it with: ollama pull {model}"
            )
        return f"Local API failed: Ollama returned HTTP {error.code} {detail}".strip()
    if isinstance(error, urllib.error.URLError) and not isinstance(
        getattr(error, "reason", None), TimeoutError
    ):
        return (
            f"Local API failed: Ollama is not reachable at {ollama_url} "
            f"({getattr(error, 'reason', error)}). Start the backend with "
            "./start-backend.sh --mode local (or both), or run 'ollama serve'."
        )
    if isinstance(error, ConnectionError):
        return f"Local API failed: Ollama is not reachable at {ollama_url} ({error})."
    return None


def _translate_one(
    text: str, source: str, target: str, ollama_url: str, model: str, max_tokens: int
) -> str:
    prompt, options = _build_request(text, source, target, model)
    options["num_predict"] = min(max_tokens, 32 + 4 * len(text))
    payload = {
        "model": model,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": options,
    }
    try:
        result = _post_json(f"{ollama_url}/api/generate", payload, REQUEST_TIMEOUT_SECONDS)
    except Exception as e:  # noqa: BLE001 - classified below
        fatal = _ollama_error_message(e, ollama_url, model)
        if fatal:
            raise TranslationError(fatal) from e
        raise _LocalCallError(str(e) or type(e).__name__) from e
    translated = _clean_translation(result.get("response", ""), text)
    if not translated:
        raise _LocalCallError("empty response")
    return translated


def translate_texts(
    config: Any,
    texts: List[str],
    languages: List[Optional[str]],
    ollama_url: str,
    debug: bool = False,
) -> List[str]:
    """Translate OCR'd texts with the local model via Ollama (no GPU work here)."""
    target = LANGUAGE_CODES.get(config.output_language)
    if target is None:
        raise TranslationError(
            f"Local translation does not support target language '{config.output_language}'."
        )
    model = config.model_name
    ollama_url = ollama_url.rstrip("/")
    max_tokens = int(config.max_tokens or 512)

    results: List[Optional[str]] = [None] * len(texts)
    jobs: List[Tuple[int, str, str]] = []
    for i, (text, source) in enumerate(zip(texts, languages)):
        if text == OCR_FAILED:
            results[i] = OCR_FAILED
        elif not _has_letters(text):
            results[i] = _normalize_punctuation(text)
        elif source is None or source not in LANGUAGE_NAMES:
            results[i] = OCR_FAILED  # unknown script: nothing sensible to translate
        elif source == target:
            results[i] = text
        else:
            jobs.append((i, text, source))

    if jobs:
        log_message(
            f"Local: translating {len(jobs)} text(s) with {model} "
            f"({PARALLEL_REQUESTS} in parallel)",
            always_print=True,
        )

        def work(job: Tuple[int, str, str]) -> Tuple[int, str]:
            i, text, source = job
            try:
                return i, _translate_one(text, source, target, ollama_url, model, max_tokens)
            except _LocalCallError as e:
                log_message(f"Local: bubble {i + 1} failed: {e}", always_print=True)
                return i, f"[Translation Error: {e}]"

        with ThreadPoolExecutor(min(PARALLEL_REQUESTS, len(jobs))) as pool:
            for i, translated in pool.map(work, jobs):
                results[i] = translated

    if debug:
        for i, (text, out) in enumerate(zip(texts, results)):
            log_message(f"Local {i + 1}: {text} -> {out}", always_print=True)
    return [r or OCR_FAILED for r in results]


# --- Status ----------------------------------------------------------------


def _get_json(url: str, timeout: float = 1.5) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def ollama_status(ollama_url: str, model: str) -> Dict[str, Any]:
    """Reachability, version and model state of the Ollama server (never raises)."""
    ollama_url = ollama_url.rstrip("/")
    status: Dict[str, Any] = {
        "url": ollama_url,
        "model": model,
        "reachable": False,
        "version": None,
        "model_installed": False,
        "model_loaded": False,
    }
    try:
        status["version"] = _get_json(f"{ollama_url}/api/version").get("version")
        status["reachable"] = True
        tags = _get_json(f"{ollama_url}/api/tags").get("models", [])
        status["model_installed"] = any(m.get("name") == model for m in tags)
        loaded = _get_json(f"{ollama_url}/api/ps").get("models", [])
        status["model_loaded"] = any(m.get("name") == model for m in loaded)
    except Exception as e:  # noqa: BLE001 - reported as unreachable / partial
        status["error"] = str(e)
    return status
