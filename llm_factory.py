"""
llm_factory.py  (v7.1)
Returns a Groq LangChain chat model that keeps working even when Groq retires models.

WHY THIS CHANGED
  Groq retired llama-3.1-8b-instant and llama-3.3-70b-versatile for free/developer
  accounts on 2026-08-16 (and several other models before/after that).  Any .env,
  Render variable or old code still pointing at them fails with "model_decommissioned".

WHAT IT DOES NOW
  1. Old / retired model names are mapped to their official replacements automatically.
  2. The list of models that are really live on your Groq account is checked once
     (cached) – dead models are skipped, so a retired name never reaches the API.
  3. If the main model fails (retired, 429 rate-limit, outage) the next model in the
     chain answers instead – every Groq model has its own rate-limit bucket.
  4. gpt-oss / qwen "reasoning" models get reasoning settings that stop them from
     burning the whole token budget on hidden thinking (which gave empty answers).
"""
import logging
import re
import threading
import time
from typing import List, Optional, Set

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)
from langchain_groq import ChatGroq
from config import cfg

logger = logging.getLogger(__name__)

# ── Retired Groq models → official replacement (source: console.groq.com/docs/deprecations)
DEPRECATED_MODELS = {
    "llama-3.1-8b-instant":                      "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile":                   "openai/gpt-oss-120b",
    "llama3-8b-8192":                            "openai/gpt-oss-20b",
    "llama3-70b-8192":                           "openai/gpt-oss-120b",
    "llama-3.1-70b-versatile":                   "openai/gpt-oss-120b",
    "gemma2-9b-it":                              "openai/gpt-oss-20b",
    "mixtral-8x7b-32768":                        "openai/gpt-oss-120b",
    "mistral-saba-24b":                          "openai/gpt-oss-120b",
    "qwen-qwq-32b":                              "openai/gpt-oss-120b",
    "qwen/qwen3-32b":                            "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b":                          "qwen/qwen3.8-27b",
    "deepseek-r1-distill-llama-70b":             "openai/gpt-oss-120b",
    "moonshotai/kimi-k2-instruct":               "openai/gpt-oss-120b",
    "moonshotai/kimi-k2-instruct-0905":          "openai/gpt-oss-120b",
    "meta-llama/llama-4-scout-17b-16e-instruct": "openai/gpt-oss-120b",
    "meta-llama/llama-4-maverick-17b-128e-instruct": "openai/gpt-oss-120b",
}

# Names that are never chat models (used only when auto-picking a live model)
_NON_CHAT = ("whisper", "guard", "safeguard", "tts", "orpheus", "embed", "compound", "muse")

_OK_TTL   = 30 * 60   # re-check live model list every 30 min
_FAIL_TTL = 5 * 60    # if Groq's list call failed, retry after 5 min
_cache = {"ts": 0.0, "ids": None, "ttl": 0}
_cache_lock = threading.Lock()


class EmptyLLMResponse(Exception):
    """Model returned no visible text (usually: reasoning ate the token budget)."""


# ── Model discovery ──────────────────────────────────────────────────────────
def normalize_model(name: str) -> str:
    """Map a retired model id to its replacement; unknown ids pass through."""
    name = (name or "").strip()
    return DEPRECATED_MODELS.get(name, name)


def _fetch_active_models() -> Optional[Set[str]]:
    if not cfg.GROQ_API_KEY:
        return None
    try:
        r = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {cfg.GROQ_API_KEY}"},
            timeout=8,
        )
        if r.status_code != 200:
            logger.warning(f"[LLM] Groq model list returned HTTP {r.status_code}")
            return None
        return {m["id"] for m in r.json().get("data", []) if m.get("active", True)}
    except Exception as e:
        logger.warning(f"[LLM] Could not fetch Groq model list: {e}")
        return None


def active_models(force: bool = False) -> Optional[Set[str]]:
    with _cache_lock:
        fresh = (time.time() - _cache["ts"]) < _cache["ttl"]
        if fresh and not force:
            return _cache["ids"]
    ids = _fetch_active_models()
    with _cache_lock:
        _cache.update(ts=time.time(), ids=ids, ttl=_OK_TTL if ids else _FAIL_TTL)
    return ids


def invalidate_models_cache() -> None:
    with _cache_lock:
        _cache["ts"] = 0.0


def model_chain(fast: bool = False) -> List[str]:
    """Ordered list of models to try: configured model first, then fallbacks."""
    primary = normalize_model(cfg.LLM_MODEL_FAST if fast else cfg.LLM_MODEL)
    extras = [normalize_model(m) for m in cfg.LLM_FALLBACK_MODELS.split(",") if m.strip()]
    chain: List[str] = []
    for m in [primary] + extras:
        if m and m not in chain:
            chain.append(m)

    live = active_models()
    if live:
        alive = [m for m in chain if m in live]
        if not alive:
            # Nothing from our list exists any more → pick any live chat model
            alive = [m for m in sorted(live) if not any(t in m.lower() for t in _NON_CHAT)][:3]
            logger.warning(f"[LLM] None of {chain} is live on Groq – using {alive}")
        if alive != chain:
            dropped = [m for m in chain if m not in alive]
            if dropped:
                logger.warning(f"[LLM] Skipping models not live on this Groq account: {dropped}")
        chain = alive
    return chain


# ── Model construction ───────────────────────────────────────────────────────
def _build(model: str, temperature: float, fast: bool) -> ChatGroq:
    kwargs = dict(
        model=model,
        temperature=temperature,
        groq_api_key=cfg.GROQ_API_KEY,
        # reasoning tokens count against max_tokens – leave room for the visible answer
        max_tokens=1500 if fast else 2048,
        request_timeout=60,
    )
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low" if fast else "medium"
    elif model.startswith("qwen/"):
        kwargs["reasoning_format"] = "hidden"
    return ChatGroq(**kwargs)


def get_llm(temperature: float = 0.1, fast: bool = False):
    """
    Return a chat model (with automatic fallback to the next model in the chain).
    fast=True  → LLM_MODEL_FAST (gpt-oss-20b)  for cheap/quick steps
    fast=False → LLM_MODEL      (gpt-oss-120b) for quality
    """
    if not cfg.GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file (or Render → Environment).\n"
            "Get a free key at: https://console.groq.com"
        )
    chain = model_chain(fast)
    if not chain:
        raise ValueError("No usable Groq model found for this API key.")
    llms = [_build(m, temperature, fast) for m in chain]
    primary, rest = llms[0], llms[1:]
    return primary.with_fallbacks(rest) if rest else primary


# ── Invocation ───────────────────────────────────────────────────────────────
def _clean(content) -> str:
    if isinstance(content, list):  # some models return content blocks
        content = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    text = content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def safe_invoke(llm, messages: list, context: str = "") -> str:
    """
    Invoke the LLM with automatic retry on transient errors.
    Returns the content string. Raises on permanent failure.
    """
    import groq

    retry_types = (
        groq.RateLimitError,
        groq.APITimeoutError,
        groq.APIConnectionError,
        groq.InternalServerError,
        httpx.TimeoutException,
        ConnectionError,
        EmptyLLMResponse,
    )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=15),
        retry=retry_if_exception_type(retry_types),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call() -> str:
        text = _clean(llm.invoke(messages).content)
        if not text:
            raise EmptyLLMResponse("model returned empty content")
        return text

    try:
        return _call()
    except Exception as exc:
        msg = str(exc).lower()
        if "decommission" in msg or "model_not_found" in msg or "does not exist" in msg:
            invalidate_models_cache()   # re-check which models are live next time
        logger.error(f"LLM call failed [{context}]: {exc}")
        raise
