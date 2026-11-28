"""config.py – CampusAI Complete Configuration (v7.1 – Render ready)"""
import os
from dotenv import load_dotenv
load_dotenv()

# Render (and most PaaS hosts) inject PORT; Render also sets RENDER=true
_ON_HOST = bool(os.getenv("PORT") or os.getenv("RENDER"))


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class Config:
    # ── LLM (Groq) ───────────────────────────────────────────────────────────
    GROQ_API_KEY:    str  = os.getenv("GROQ_API_KEY", "")
    LLM_MODEL:       str  = os.getenv("LLM_MODEL",       "openai/gpt-oss-120b")
    LLM_MODEL_FAST:  str  = os.getenv("LLM_MODEL_FAST",  "openai/gpt-oss-20b")
    # Tried in order if the main model is retired / rate-limited / unavailable
    LLM_FALLBACK_MODELS: str = os.getenv(
        "LLM_FALLBACK_MODELS",
        "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b",
    )

    # ── RAG ──────────────────────────────────────────────────────────────────
    EMBEDDING_MODEL:   str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    # auto = fastembed (light, ONNX) → huggingface → keyword (BM25) fallback
    EMBEDDING_BACKEND: str = os.getenv("EMBEDDING_BACKEND", "auto")
    MODEL_CACHE_DIR:   str = os.getenv("MODEL_CACHE_DIR", "data/model_cache")
    FAISS_INDEX_PATH:  str = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
    POLICIES_DIR:      str = os.getenv("POLICIES_DIR", "data/policies")
    RAG_WAIT_SECONDS:  int = int(os.getenv("RAG_WAIT_SECONDS", "120"))

    # ── Database ─────────────────────────────────────────────────────────────
    # On Render use a persistent disk path, e.g. /var/data/campus.db  (paid plans)
    DB_PATH:         str  = os.getenv("DB_PATH", "data/campus.db")

    # ── Login sessions (survive page refresh) ────────────────────────────────
    SECRET_KEY:      str  = os.getenv("SECRET_KEY", "")
    SESSION_HOURS:   int  = int(os.getenv("SESSION_HOURS", "72"))

    # ── Email ────────────────────────────────────────────────────────────────
    # auto = Brevo API → Resend API → SMTP   (Render FREE blocks SMTP ports!)
    EMAIL_PROVIDER:     str = os.getenv("EMAIL_PROVIDER", "auto")
    BREVO_API_KEY:      str = os.getenv("BREVO_API_KEY", "")
    RESEND_API_KEY:     str = os.getenv("RESEND_API_KEY", "")
    EMAIL_FROM:         str = os.getenv("EMAIL_FROM", "CampusAI")          # display name
    EMAIL_FROM_ADDRESS: str = os.getenv("EMAIL_FROM_ADDRESS", "")          # sender address
    SMTP_HOST:       str  = os.getenv("SMTP_HOST",  "smtp.gmail.com")
    SMTP_PORT:       int  = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USER:       str  = os.getenv("SMTP_USER",  "")
    SMTP_PASS:       str  = os.getenv("SMTP_PASS",  "")

    # ── Server ───────────────────────────────────────────────────────────────
    APP_HOST:        str  = os.getenv("APP_HOST", "0.0.0.0" if _ON_HOST else "127.0.0.1")
    APP_PORT:        int  = int(os.getenv("PORT", os.getenv("APP_PORT", "8001")))
    DEBUG:           bool = _env_bool("DEBUG", not _ON_HOST)
    MAX_SUPERVISOR_RETRIES: int = int(os.getenv("MAX_SUPERVISOR_RETRIES", "2"))
    FRONTEND_DIR:    str  = os.getenv("FRONTEND_DIR", "frontend")

cfg = Config()
