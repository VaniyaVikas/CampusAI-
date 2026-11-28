"""main.py – CampusAI v7.1  |  ONE command: python main.py   (local run)

On Render you do NOT use this file – the start command is
    uvicorn api:app --host 0.0.0.0 --port $PORT
(see render.yaml).  Everything else (policy index, database, sessions) is automatic.
"""
import os, sys, logging
from pathlib import Path


def setup_logging():
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    for n in ["sentence_transformers", "transformers", "httpx", "httpcore", "faiss", "watchfiles", "urllib3"]:
        logging.getLogger(n).setLevel(logging.WARNING)


def fix_env():
    """Create .env if missing and migrate retired Groq model names to working ones."""
    env = Path(".env")
    if not env.exists():
        if Path(".env.example").exists():
            import shutil; shutil.copy(".env.example", ".env")
            print("⚠️  .env created — add your GROQ_API_KEY!")
        return
    content = env.read_text(encoding="utf-8")
    import re; changed = False

    # An embedding-model name pasted into LLM_MODEL_FAST by mistake
    for b in ["all-MiniLM", "all-minilm", "paraphrase-multilingual", "sentence-transformers", "MiniLM"]:
        if re.search(rf"LLM_MODEL_FAST=.*{b}", content, re.IGNORECASE):
            content = re.sub(r"LLM_MODEL_FAST=.*", "LLM_MODEL_FAST=openai/gpt-oss-20b", content)
            changed = True; print("✅ Fixed: LLM_MODEL_FAST → openai/gpt-oss-20b")

    # Groq retired these models (llama-3.1-8b-instant / llama-3.3-70b-versatile on 2026-08-16 …)
    from llm_factory import DEPRECATED_MODELS
    for old, new in DEPRECATED_MODELS.items():
        pat = re.compile(rf"^(LLM_MODEL(?:_FAST)?\s*=\s*){re.escape(old)}\s*$", re.MULTILINE)
        if pat.search(content):
            content = pat.sub(rf"\g<1>{new}", content); changed = True
            print(f"✅ Fixed: retired model {old} → {new}")
    if changed:
        env.write_text(content, encoding="utf-8")
    from dotenv import load_dotenv; load_dotenv(override=True)


def check_key():
    from dotenv import load_dotenv; load_dotenv(override=True)
    key = os.getenv("GROQ_API_KEY", "")
    if not key or key == "your_groq_api_key_here":
        print("\n" + "=" * 52 + "\n  ❌ GROQ_API_KEY not set!\n  Edit .env and add your key\n  Get free key: https://console.groq.com\n" + "=" * 52)
        sys.exit(1)
    print(f"✅ API key: {key[:8]}...")


def prepare_rag():
    """Build/load the policy index now so the first question is already answered from it."""
    import rag
    print("\n🔄 Preparing policy knowledge base (automatic, first run downloads a ~90 MB model)...")
    st = rag.ensure_index()
    if st["mode"] == "faiss":
        print(f"✅ RAG ready — {st['chunks']} chunks (semantic search)")
    elif st["mode"] == "bm25":
        print(f"✅ RAG ready — {st['chunks']} chunks (keyword search; embedding model unavailable)")
    else:
        print("⚠️  No policy files in data/policies — add .txt/.pdf files")


if __name__ == "__main__":
    setup_logging()
    print("\n" + "=" * 52)
    print("  🎓 CampusAI v7.1 — College Administration AI")
    print("=" * 52)
    print("\n🔧 Pre-flight checks...")
    fix_env(); check_key(); prepare_rag()
    from config import cfg
    host = "127.0.0.1" if cfg.APP_HOST == "0.0.0.0" else cfg.APP_HOST
    print("\n" + "=" * 52)
    print(f"  🌐 Open  →  http://{host}:{cfg.APP_PORT}")
    print(f"  📖 Docs  →  http://{host}:{cfg.APP_PORT}/api/docs")
    print(f"  🤖 Model →  {cfg.LLM_MODEL}")
    print(f"  ⚡ Fast  →  {cfg.LLM_MODEL_FAST}")
    print("=" * 52 + "\n")
    import uvicorn
    uvicorn.run("api:app", host=cfg.APP_HOST, port=cfg.APP_PORT,
                reload=cfg.DEBUG, log_level="info")
