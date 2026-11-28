"""
rag.py – CampusAI automatic RAG layer  (v7.1)

GOAL: nobody ever has to run an "ingest" step by hand – locally or on Render.

HOW IT WORKS
  • On server start a background thread calls ensure_index():
        1. reads data/policies/*.txt|pdf and splits them into chunks
        2. loads an embedding model  (fastembed → huggingface → none)
        3. if a saved FAISS index matches the current policy files + embedding model
           it is simply loaded (takes a second); otherwise it is rebuilt and saved
  • Changing / adding a policy file is picked up automatically on the next start.
  • If no embedding model can be loaded (no network, low memory …) the app does NOT
    break: retrieval falls back to BM25 keyword search over the same chunks, so the
    chatbot still answers from the policy documents.
  • Build step on Render:  python tools/ingest_policies.py --warmup
    (downloads the model into data/model_cache and saves the index once, so every
     later start is fast and offline-safe).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from config import cfg

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
CHUNK_SIZE, CHUNK_OVERLAP = 500, 80
META_FILE = "index_meta.json"
INDEX_VERSION = "2"          # bump to force every deployment to rebuild once

DEPT_KEYWORDS = {
    "exam":      ["exam", "atkt", "result", "revaluation", "hall"],
    "admin":     ["admin", "fee", "admission", "attendance", "fines"],
    "placement": ["placement", "helpdesk", "grievance", "internship"],
    "library":   ["library", "book", "borrow"],
    "hostel":    ["hostel", "room", "mess"],
}


def _abs(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def policies_dir() -> Path:  return _abs(cfg.POLICIES_DIR)
def index_dir() -> Path:     return _abs(cfg.FAISS_INDEX_PATH)
def cache_dir() -> Path:     return _abs(cfg.MODEL_CACHE_DIR)


def detect_department(filename: str) -> str:
    name = filename.lower()
    for dept, kws in DEPT_KEYWORDS.items():
        if any(k in name for k in kws):
            return dept
    return "general"


# ═════════════════════════════════════════════════════════════════════════════
# 1. Documents → chunks
# ═════════════════════════════════════════════════════════════════════════════
def load_chunks() -> list:
    """Read every .txt/.pdf in the policies folder and return LangChain Documents (chunks)."""
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pdir = policies_dir()
    if not pdir.is_dir():
        logger.warning(f"[RAG] Policies directory not found: {pdir}")
        return []

    docs = []
    for f in sorted(pdir.iterdir()):
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(f))
            elif ext == ".txt":
                loader = TextLoader(str(f), encoding="utf-8")
            else:
                continue
            raw = loader.load()
        except Exception as e:
            logger.warning(f"[RAG] Could not load {f.name}: {e}")
            continue
        dept = detect_department(f.name)
        for d in raw:
            d.metadata["source"] = f.name
            d.metadata["department"] = dept
        docs.extend(raw)

    if not docs:
        return []
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(docs)


def _fingerprint(chunks: list, embedder_id: str) -> str:
    h = hashlib.sha256()
    h.update(f"{INDEX_VERSION}|{CHUNK_SIZE}|{CHUNK_OVERLAP}|{embedder_id}".encode())
    for c in chunks:
        h.update(c.metadata.get("source", "").encode())
        h.update(b"\x00")
        h.update(c.page_content.encode("utf-8", "ignore"))
        h.update(b"\x01")
    return h.hexdigest()


# ═════════════════════════════════════════════════════════════════════════════
# 2. BM25 keyword search (always available – needs no model, no network)
# ═════════════════════════════════════════════════════════════════════════════
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be been being but by can could do does for from has have how i if in "
    "into is it its me my of on or our so than that the their them then there these they this "
    "to too was we what when where which who why will with would you your am very".split()
)


def _stem(w: str) -> str:
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text: str) -> List[str]:
    return [_stem(w) for w in _WORD.findall((text or "").lower()) if len(w) > 1 and w not in _STOP]


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.n = len(docs)
        self.avgdl = (sum(len(d) for d in docs) / self.n) if self.n else 0.0
        self.tf = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q_tokens: List[str]) -> List[float]:
        out = [0.0] * self.n
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i]) or 1
            s = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                    )
            out[i] = s
        return out


# ═════════════════════════════════════════════════════════════════════════════
# 3. Embedding model (light ONNX first, heavy torch only if you ask for it)
# ═════════════════════════════════════════════════════════════════════════════
_emb_lock = threading.Lock()
_emb = None
_emb_id: Optional[str] = None
_emb_fail_ts = 0.0
_EMB_RETRY_SECONDS = 300


def _make_embeddings(backend: str):
    cache_dir().mkdir(parents=True, exist_ok=True)
    if backend == "fastembed":
        from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
        model = cfg.EMBEDDING_MODEL
        if "/" not in model:
            model = f"sentence-transformers/{model}"
        return FastEmbedEmbeddings(model_name=model, cache_dir=str(cache_dir())), f"fastembed:{model}"
    if backend == "huggingface":
        os.environ.setdefault("HF_HOME", str(cache_dir()))
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(cache_dir()))
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore
        emb = HuggingFaceEmbeddings(
            model_name=cfg.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        return emb, f"hf:{cfg.EMBEDDING_MODEL}"
    raise ValueError(f"unknown embedding backend {backend!r}")


def get_embeddings():
    """Return an embeddings object, or None if none can be loaded (→ BM25 mode)."""
    global _emb, _emb_id, _emb_fail_ts
    with _emb_lock:
        if _emb is not None:
            return _emb
        if _emb_fail_ts and time.time() - _emb_fail_ts < _EMB_RETRY_SECONDS:
            return None
        backend = (cfg.EMBEDDING_BACKEND or "auto").strip().lower()
        order = {
            "auto": ["fastembed", "huggingface"],
            "fastembed": ["fastembed"],
            "huggingface": ["huggingface"],
        }.get(backend, [])           # "none" / "bm25" / anything else → keyword only
        errors = []
        for b in order:
            try:
                emb, eid = _make_embeddings(b)
                emb.embed_query("warm up")          # forces model download / load now
                _emb, _emb_id = emb, eid
                logger.info(f"[RAG] Embedding model ready: {eid}")
                return emb
            except Exception as e:                  # ImportError, network, memory …
                errors.append(f"{b}: {type(e).__name__}: {str(e)[:160]}")
        _emb_fail_ts = time.time()
        if order:
            logger.warning(f"[RAG] No embedding model available ({'; '.join(errors)}). "
                           f"Using BM25 keyword retrieval instead.")
        return None


# ═════════════════════════════════════════════════════════════════════════════
# 4. Shared state + index lifecycle
# ═════════════════════════════════════════════════════════════════════════════
class _State:
    def __init__(self):
        self.build_lock = threading.RLock()
        self.ready = threading.Event()
        self.mode = "init"                 # init | faiss | bm25 | empty
        self.vs = None
        self.chunks: list = []
        self.bm25: Optional[BM25] = None
        self.embedder: Optional[str] = None
        self.error: Optional[str] = None
        self.building = False
        self.updated = 0.0


S = _State()
_started = False
_start_lock = threading.Lock()


def _read_meta(idx: Path) -> dict:
    try:
        return json.loads((idx / META_FILE).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _do_build(force: bool) -> None:
    chunks = load_chunks()
    S.chunks = chunks
    S.bm25 = BM25([tokenize(c.page_content) for c in chunks]) if chunks else None
    if not chunks:
        S.vs, S.mode = None, "empty"
        logger.warning("[RAG] No policy documents found – add .txt/.pdf to data/policies/")
        return

    emb = get_embeddings()
    if emb is None:
        S.vs, S.mode, S.embedder = None, "bm25", None
        return

    from langchain_community.vectorstores import FAISS
    idx = index_dir()
    fp = _fingerprint(chunks, _emb_id or "")
    meta = _read_meta(idx)
    files_ok = (idx / "index.faiss").exists() and (idx / "index.pkl").exists()

    if not force and files_ok and meta.get("fingerprint") == fp:
        try:
            S.vs = FAISS.load_local(str(idx), emb, allow_dangerous_deserialization=True)
            S.mode, S.embedder, S.error = "faiss", _emb_id, None
            logger.info(f"[RAG] FAISS index loaded ({len(chunks)} chunks)")
            return
        except Exception as e:
            logger.warning(f"[RAG] Saved index unreadable ({e}) - rebuilding")

    logger.info(f"[RAG] Building FAISS index from {len(chunks)} chunks ...")
    vs = FAISS.from_documents(chunks, emb)
    try:
        idx.mkdir(parents=True, exist_ok=True)
        vs.save_local(str(idx))
        (idx / META_FILE).write_text(
            json.dumps({"fingerprint": fp, "embedder": _emb_id, "chunks": len(chunks),
                        "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}),
            encoding="utf-8",
        )
    except Exception as e:             # read-only disk etc. - still usable in memory
        logger.warning(f"[RAG] Could not save index to disk: {e}")
    S.vs, S.mode, S.embedder, S.error = vs, "faiss", _emb_id, None


def ensure_index(force: bool = False) -> dict:
    """Load or (re)build the retrieval index. Safe to call repeatedly / from any thread."""
    with S.build_lock:
        S.building = True
        try:
            _do_build(force)
        except Exception as e:
            S.error = f"{type(e).__name__}: {e}"
            logger.exception("[RAG] Index build failed - falling back to keyword search")
            if S.vs is None:
                S.mode = "bm25" if S.chunks else "empty"
        finally:
            S.building = False
            S.updated = time.time()
            S.ready.set()
    return status()


def start_background() -> None:
    """Called once at server start: build/load the index without blocking the server."""
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    threading.Thread(target=ensure_index, name="rag-warmup", daemon=True).start()


def get_vectorstore():
    """FAISS store if available (waits for warm-up on the very first requests), else None."""
    global _started
    with _start_lock:
        first_use = not _started
        _started = True
    if first_use:
        ensure_index()                       # nobody warmed up yet → do it now
    else:
        S.ready.wait(cfg.RAG_WAIT_SECONDS)
    _maybe_retry_embeddings()
    return S.vs


def _maybe_retry_embeddings() -> None:
    """If we are in keyword mode only because of a temporary failure, try again later."""
    if (S.mode == "bm25" and not S.building
            and (cfg.EMBEDDING_BACKEND or "auto").lower() not in ("none", "bm25")
            and _emb_fail_ts and time.time() - _emb_fail_ts > _EMB_RETRY_SECONDS):
        threading.Thread(target=ensure_index, name="rag-retry", daemon=True).start()


def lexical_search(query: str, k: int = 5) -> List[Dict]:
    """BM25 retrieval over the policy chunks – the no-model fallback."""
    if not S.bm25 or not S.chunks:
        return []
    scores = S.bm25.scores(tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    best = scores[top[0]] if top and scores[top[0]] > 0 else 0.0
    if best <= 0:
        return []
    out = []
    for i in top:
        if scores[i] <= 0:
            continue
        c = S.chunks[i]
        out.append({
            "content": c.page_content,
            "source": c.metadata.get("source", "unknown"),
            "department": c.metadata.get("department", "general"),
            "score": round(scores[i] / best, 4),
        })
    return out


def status() -> dict:
    idx = index_dir()
    return {
        "ready": S.ready.is_set() and S.mode in ("faiss", "bm25"),
        "mode": S.mode,                       # faiss | bm25 | empty | init
        "chunks": len(S.chunks),
        "embedder": S.embedder,
        "building": S.building,
        "index_files": (idx / "index.faiss").exists() and (idx / "index.pkl").exists(),
        "error": S.error,
    }
