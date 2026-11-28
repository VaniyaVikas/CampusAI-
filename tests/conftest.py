"""Shared test setup – every test run uses a throw-away database and keyword-only RAG."""
import os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

_tmp = tempfile.mkdtemp(prefix="campusai-test-")
os.environ["DB_PATH"] = os.path.join(_tmp, "campus.db")          # read by database.py at import
os.environ["EMBEDDING_BACKEND"] = "none"                          # no model download in tests
os.environ["SECRET_KEY"] = "test-secret"
os.environ["GROQ_API_KEY"] = ""
