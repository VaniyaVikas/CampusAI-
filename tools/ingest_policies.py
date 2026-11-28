"""
tools/ingest_policies.py  (v7.1)

You normally NEVER need to run this: the server builds / reloads the policy index
automatically every time it starts (see rag.py).  It exists for two reasons:

  • Render BUILD step  →  python tools/ingest_policies.py --warmup
        downloads the embedding model into data/model_cache and saves the FAISS index,
        so the live server starts instantly and does not depend on the network.
  • Manual rebuild      →  python tools/ingest_policies.py --force

Usage:
    python tools/ingest_policies.py              # build only if policies changed
    python tools/ingest_policies.py --warmup     # same, tuned for deploy builds
    python tools/ingest_policies.py --force      # always rebuild
"""
import os
import sys
import argparse
import logging

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
os.chdir(ROOT_DIR)

import rag                      # noqa: E402
from config import cfg          # noqa: E402


def main(force: bool = False, warmup: bool = False) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"\n{'='*60}\n  CampusAI Policy Ingestion\n{'='*60}")
    print(f"  Policies dir : {rag.policies_dir()}")
    print(f"  Index path   : {rag.index_dir()}")
    print(f"  Embedding    : {cfg.EMBEDDING_MODEL}  (backend: {cfg.EMBEDDING_BACKEND})")
    print(f"  Model cache  : {rag.cache_dir()}")
    print(f"{'='*60}\n")

    if not rag.policies_dir().is_dir():
        print(f"  ERROR: policies directory not found: {rag.policies_dir()}")
        return 1

    st = rag.ensure_index(force=force)

    if st["mode"] == "empty":
        print("  ERROR: no .txt / .pdf policy files found in the policies directory.")
        return 1
    if st["mode"] == "faiss":
        print(f"  ✅ FAISS index ready - {st['chunks']} chunks, embedder = {st['embedder']}")
    else:
        print(f"  ⚠️  Embedding model could not be loaded here - {st['chunks']} chunks will be "
              f"served by keyword (BM25) search.\n"
              f"     The server retries the embedding model on its own when it starts.")
    print("\n  Done.\n")
    return 0          # never fail a deploy build because of the optional model download


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build / refresh the CampusAI policy index")
    ap.add_argument("--force", action="store_true", help="always rebuild the index")
    ap.add_argument("--warmup", action="store_true", help="deploy-build mode (build if needed)")
    a = ap.parse_args()
    sys.exit(main(force=a.force, warmup=a.warmup))
