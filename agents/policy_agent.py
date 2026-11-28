"""
agents/policy_agent.py  (v7.1)

Retrieval is handled by rag.py, which builds / loads the index AUTOMATICALLY at
server start (no manual ingest step).  Order of preference:
    1. FAISS semantic search  + keyword re-rank   (normal mode)
    2. BM25 keyword search over the same policy chunks (if no embedding model could
       be loaded, e.g. low memory / no network) – the chatbot still answers from policies.
"""
import re
import logging
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from config import cfg
import rag
from llm_factory import get_llm, safe_invoke
from state import AgentState, PolicyChunk

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """You are a college policy analyst.
Given retrieved policy excerpts and a student query, write a concise policy summary (3-5 sentences)
covering ONLY the rules relevant to this query.
Do NOT add information absent from the excerpts.
Output plain text only – no markdown, no bullet points."""

# ── BM25 keyword re-ranker ────────────────────────────────────────────────────
def _bm25_rerank(query: str, chunks: List[PolicyChunk], top_k: int = 5) -> List[PolicyChunk]:
    """
    Simple keyword overlap re-ranking (no extra dep).
    Boosts chunks that share words with the query.
    """
    q_words = set(re.sub(r"[^a-z0-9\s]", "", query.lower()).split())
    scored = []
    for chunk in chunks:
        c_words = set(re.sub(r"[^a-z0-9\s]", "", chunk["content"].lower()).split())
        overlap  = len(q_words & c_words)
        # Hybrid score: 70% semantic (from FAISS) + 30% BM25-style keyword overlap
        bm25_score = overlap / (len(q_words) + 1)
        hybrid     = 0.7 * chunk["score"] + 0.3 * bm25_score
        scored.append((hybrid, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    result = [c for _, c in scored[:top_k]]
    # Update scores to reflect hybrid ranking
    for i, chunk in enumerate(result):
        chunk["score"] = round(scored[i][0], 4)
    return result


# ── Vectorstore access (index is built / loaded automatically by rag.py) ─────────
def get_vectorstore():
    """Return the FAISS vectorstore, or None when running in keyword (BM25) mode."""
    return rag.get_vectorstore()


# ── Agent node ────────────────────────────────────────────────────────────────
def policy_agent(state: AgentState) -> AgentState:
    """LangGraph node: retrieve relevant policy chunks (hybrid) and summarise."""
    query = state.get("normalized_query") or state["raw_query"]
    vs    = get_vectorstore()

    retrieved: List[PolicyChunk] = []

    if vs is None:
        # Keyword (BM25) fallback – same documents, no embedding model needed
        for c in rag.lexical_search(query, k=5):
            retrieved.append(PolicyChunk(
                content=c["content"], source=c["source"],
                department=c["department"], score=c["score"],
            ))
        if not retrieved:
            if rag.S.mode in ("empty", "init"):
                msg = ("Policy database not yet initialised. Add .txt/.pdf files to "
                       "data/policies/ and restart the server.")
            else:
                msg = "No matching policy section was found for this question."
            return {
                **state,
                "retrieved_policies": [],
                "policy_summary":     msg,
                "errors": state.get("errors", []) + ["PolicyAgent: no policy chunks retrieved."],
            }
        return _summarise(state, query, retrieved)

    # ── FAISS semantic search ─────────────────────────────────────────────────
    try:
        docs_with_scores = vs.similarity_search_with_score(query, k=8)
        for doc, dist in docs_with_scores:
            # FIX: FAISS returns L2 distance; convert to 0-1 similarity
            # similarity = 1 / (1 + distance)   works for any non-negative distance
            similarity = round(1.0 / (1.0 + float(dist)), 4)
            retrieved.append(
                PolicyChunk(
                    content=doc.page_content,
                    source=doc.metadata.get("source", "unknown"),
                    department=doc.metadata.get("department", "general"),
                    score=similarity,
                )
            )
    except Exception as e:
        logger.error(f"PolicyAgent FAISS retrieval error: {e}")
        return {
            **state,
            "retrieved_policies": [],
            "policy_summary":     "Could not retrieve policies due to an internal error.",
            "errors": state.get("errors", []) + [f"PolicyAgent retrieval error: {e}"],
        }

    # ── Hybrid re-rank (semantic + keyword) ───────────────────────────────────
    if retrieved:
        retrieved = _bm25_rerank(query, retrieved, top_k=5)

    return _summarise(state, query, retrieved)


def _summarise(state: AgentState, query: str, retrieved: List[PolicyChunk]) -> AgentState:
    """LLM policy summary over the retrieved chunks."""
    llm = get_llm(temperature=0.0, fast=False)
    excerpts = "\n\n".join(
        f"[{p['source']} | {p['department']} | score:{p['score']}]\n{p['content']}"
        for p in retrieved
    )
    messages = [
        SystemMessage(content=SUMMARY_PROMPT),
        HumanMessage(content=f"Student query: {query}\n\nPolicy excerpts:\n{excerpts}"),
    ]

    try:
        policy_summary = safe_invoke(llm, messages, context="PolicyAgent-summary")
    except Exception as e:
        logger.warning(f"PolicyAgent summary LLM failed, using raw excerpts: {e}")
        policy_summary = excerpts[:1200]

    return {
        **state,
        "retrieved_policies": retrieved,
        "policy_summary":     policy_summary,
    }
