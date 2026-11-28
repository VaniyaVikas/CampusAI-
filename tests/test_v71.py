"""
tests/test_v71.py – tests for the v7.1 additions:
refresh-proof login tokens, Groq model migration, automatic RAG, email providers, API.
Run with: pytest tests/ -v
"""
import time
import pytest
from unittest.mock import patch, MagicMock


# ── auth tokens ──────────────────────────────────────────────────────────────
class TestAuthTokens:
    def test_roundtrip(self):
        import auth
        tok = auth.create_token("S001", "student")
        assert auth.verify_token(tok) == ("S001", "student")

    def test_tampered_token_rejected(self):
        import auth
        tok = auth.create_token("S001", "student")
        body, sig = tok.split(".")
        forged = auth.create_token("A001", "admin").split(".")[0] + "." + sig
        assert auth.verify_token(forged) is None
        assert auth.verify_token(tok[:-2] + "00") is None
        assert auth.verify_token("garbage") is None
        assert auth.verify_token("") is None

    def test_expired_token_rejected(self):
        import auth
        tok = auth.create_token("S001", "student", hours=-1)
        assert auth.verify_token(tok) is None


# ── Groq model migration / fallback ─────────────────────────────────────────
class TestLLMFactory:
    def test_retired_models_are_migrated(self):
        from llm_factory import normalize_model
        assert normalize_model("llama-3.3-70b-versatile") == "openai/gpt-oss-120b"
        assert normalize_model("llama-3.1-8b-instant") == "openai/gpt-oss-20b"
        assert normalize_model("qwen/qwen3.6-27b") == "qwen/qwen3.8-27b"
        assert normalize_model("openai/gpt-oss-120b") == "openai/gpt-oss-120b"

    def test_chain_skips_models_not_live(self):
        import llm_factory as L
        from config import cfg
        cfg.GROQ_API_KEY = "x"
        try:
            with patch.object(L, "active_models", return_value={"openai/gpt-oss-20b", "whisper-large-v3"}):
                assert L.model_chain(False) == ["openai/gpt-oss-20b"]
            with patch.object(L, "active_models", return_value={"brand/new-chat-model", "whisper-large-v3"}):
                assert L.model_chain(False) == ["brand/new-chat-model"]      # auto-picks a live chat model
            with patch.object(L, "active_models", return_value=None):        # Groq list unreachable → trust config
                assert L.model_chain(True)[0] == "openai/gpt-oss-20b"
        finally:
            cfg.GROQ_API_KEY = ""

    def test_missing_key_gives_clear_error(self):
        from llm_factory import get_llm
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            get_llm()

    def test_think_tags_and_empty_content_handled(self):
        from llm_factory import safe_invoke, _clean
        assert _clean("<think>hmm</think>Final answer") == "Final answer"
        llm = MagicMock(); llm.invoke.return_value = MagicMock(content="ok")
        assert safe_invoke(llm, ["x"]) == "ok"


# ── automatic RAG (keyword mode is what runs in tests) ──────────────────────
class TestRAG:
    def test_auto_index_serves_policy_chunks_without_any_manual_ingest(self):
        import rag
        st = rag.ensure_index()
        assert st["mode"] in ("bm25", "faiss")
        assert st["chunks"] >= 15 and st["ready"]
        hits = rag.lexical_search("ATKT eligibility backlogs", 3)
        assert hits and any("ATKT" in h["content"] for h in hits)
        assert all(0 < h["score"] <= 1 for h in hits)

    def test_hall_ticket_question_finds_hall_ticket_policy(self):
        import rag
        rag.ensure_index()
        top = rag.lexical_search("minimum attendance for hall ticket", 1)[0]
        assert "Hall Ticket" in top["content"]

    def test_policy_agent_end_to_end_uses_policies_when_no_embeddings(self):
        import rag
        from agents.policy_agent import policy_agent
        rag.ensure_index()
        with patch("agents.policy_agent.get_llm") as m:
            m.return_value.invoke.return_value = MagicMock(content="summary")
            out = policy_agent({"raw_query": "ATKT backlogs", "normalized_query": "ATKT backlogs allowed?", "errors": []})
        assert out["retrieved_policies"] and out["policy_summary"] == "summary"


# ── email providers ─────────────────────────────────────────────────────────
class TestEmail:
    def setup_method(self):
        from config import cfg
        self.cfg = cfg
        self.saved = (cfg.BREVO_API_KEY, cfg.RESEND_API_KEY, cfg.EMAIL_FROM_ADDRESS,
                      cfg.SMTP_USER, cfg.SMTP_PASS, cfg.EMAIL_PROVIDER)
        cfg.BREVO_API_KEY = cfg.RESEND_API_KEY = cfg.EMAIL_FROM_ADDRESS = cfg.SMTP_USER = cfg.SMTP_PASS = ""
        cfg.EMAIL_PROVIDER = "auto"

    def teardown_method(self):
        c = self.cfg
        (c.BREVO_API_KEY, c.RESEND_API_KEY, c.EMAIL_FROM_ADDRESS, c.SMTP_USER, c.SMTP_PASS, c.EMAIL_PROVIDER) = self.saved

    def test_not_configured_is_reported_clearly(self):
        from tools.email_tool import send_email_detailed, active_provider
        assert active_provider() == "none"
        ok, prov, msg = send_email_detailed("a@b.com", "s", "b")
        assert not ok and "not configured" in msg

    def test_brevo_used_over_https_not_smtp(self):
        from tools.email_tool import send_email_detailed, active_provider
        self.cfg.BREVO_API_KEY, self.cfg.EMAIL_FROM_ADDRESS = "key", "noreply@college.edu"
        self.cfg.SMTP_USER, self.cfg.SMTP_PASS = "u@gmail.com", "pw"       # SMTP also set, Brevo must win
        assert active_provider() == "brevo"
        with patch("tools.email_tool.httpx.post", return_value=MagicMock(status_code=201, text="{}")) as p:
            ok, prov, _ = send_email_detailed("student@x.com", "Hi", "Body")
        assert ok and prov == "brevo"
        assert p.call_args.args[0] == "https://api.brevo.com/v3/smtp/email"
        assert p.call_args.kwargs["headers"]["api-key"] == "key"
        assert p.call_args.kwargs["json"]["to"] == [{"email": "student@x.com"}]

    def test_provider_error_is_returned_not_raised(self):
        from tools.email_tool import send_email_detailed
        self.cfg.BREVO_API_KEY, self.cfg.EMAIL_FROM_ADDRESS = "bad", "noreply@college.edu"
        with patch("tools.email_tool.httpx.post", return_value=MagicMock(status_code=401, text="Key not found")):
            ok, _, msg = send_email_detailed("student@x.com", "Hi", "Body")
        assert not ok and "401" in msg

    def test_invalid_recipient(self):
        from tools.email_tool import send_email_detailed
        ok, _, msg = send_email_detailed("not-an-email", "s", "b")
        assert not ok and "Invalid" in msg


# ── API ─────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import api
    with TestClient(api.app) as c:
        yield c


class TestAPI:
    def test_login_returns_token_and_me_restores_session(self, client):
        r = client.post("/auth/login", json={"user_id": "S001", "password": "pass123", "user_type": "student"})
        assert r.status_code == 200
        tok = r.json()["token"]; assert tok
        me = client.get("/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert me.status_code == 200
        assert me.json()["user"]["student_id"] == "S001"
        assert "password_hash" not in me.json()["user"]
        assert me.json()["user_type"] == "student"

    def test_admin_session_restores_as_admin(self, client):
        r = client.post("/auth/login", json={"user_id": "A001", "password": "admin123", "user_type": "admin"})
        tok = r.json()["token"]
        me = client.get("/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert me.status_code == 200 and me.json()["user_type"] == "admin"
        assert me.json()["user"]["admin_id"] == "A001"

    def test_me_rejects_missing_or_bad_token(self, client):
        assert client.get("/auth/me").status_code == 401
        assert client.get("/auth/me", headers={"Authorization": "Bearer abc.def"}).status_code == 401

    def test_wrong_password_still_401(self, client):
        r = client.post("/auth/login", json={"user_id": "S001", "password": "nope", "user_type": "student"})
        assert r.status_code == 401

    def test_static_files_are_served(self, client):
        assert client.get("/static/css/style.css").status_code == 200
        assert client.get("/static/js/app.js").status_code == 200

    def test_frontend_served_and_unknown_api_path_404(self, client):
        r = client.get("/")
        assert r.status_code == 200 and "CampusAI" in r.text
        assert client.get("/tools/does-not-exist").status_code in (404, 405)

    def test_health_reports_rag_and_email(self, client):
        import rag; rag.ensure_index()
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["version"] == "7.1.0"
        assert h["rag_ready"] is True and h["rag_chunks"] >= 15
        assert h["email_provider"] in ("none", "brevo", "resend", "smtp")
        assert h["model"].startswith("openai/")

    def test_test_email_endpoint_reports_real_result(self, client):
        with patch("api.send_email_detailed", return_value=(False, "none", "Email is not configured.")):
            r = client.post("/tools/test-email", json={"to": "a@b.com"})
        assert r.status_code == 200 and r.json()["success"] is False and "not configured" in r.json()["detail"]

    def test_deadlines_and_notices_not_duplicated_on_restart(self, client):
        import database
        n1 = len(database.get_deadlines()); m1 = len(database.get_notices())
        database.init_database()
        assert len(database.get_deadlines()) == n1 and len(database.get_notices()) == m1

    def test_query_emails_student_for_form_style_answers(self, client):
        """Answers about ATKT/forms used to skip email – now every approved policy answer is mailed."""
        from state import ActionType
        fake = {"action": {"action_type": ActionType.FORM_SUGGESTION, "subject": "ATKT", "ticket_id": "T-1"},
                "decision": {"outcome": "allowed", "confidence": 0.9}, "final_response": "You may apply.",
                "supervisor_approved": True, "intent": "atkt_form_eligibility"}
        with patch("api.run_query", return_value=fake), patch("api.send_email") as se:
            r = client.post("/query", json={"query": "ATKT?", "user_id": "S001", "user_type": "student"})
            time.sleep(0.2)
        assert r.status_code == 200 and r.json()["response"] == "You may apply."
        assert se.called and se.call_args.args[0] == "arjun@gtu.ac.in"

    def test_query_does_not_email_plain_chat(self, client):
        from state import ActionType
        fake = {"action": {"action_type": ActionType.INFORMATION_ONLY, "ticket_id": "T-2"},
                "decision": {"outcome": "allowed", "confidence": 1.0}, "final_response": "Hello!",
                "supervisor_approved": True, "intent": "general_inquiry"}
        with patch("api.run_query", return_value=fake), patch("api.send_email") as se:
            client.post("/query", json={"query": "hi", "user_id": "S001", "user_type": "student"})
            time.sleep(0.2)
        assert not se.called


class TestDatabaseHonestResults:
    def test_unknown_ids_do_not_report_success(self):
        import database
        assert database.update_student("NO-SUCH-ID", {"name": "x"}) is False
        assert database.delete_student("NO-SUCH-ID") is False
        assert database.update_ticket("NO-SUCH-TKT", {"status": "closed"}) is False

    def test_real_updates_still_succeed(self):
        import database
        assert database.update_student("S003", {"attendance": 0}) is True      # 0 is a legitimate value
        assert database.get_student("S003")["attendance"] == 0
        assert database.update_ticket("TKT-001", {"status": "in_progress"}) is True
