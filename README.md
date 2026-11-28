# 🎓 CampusAI v7.1 — College Administration AI

5-agent system (Query → Policy/RAG → Decision → Action → Supervisor) with a web UI for students and admins.

## What's new in v7.1
| | |
|---|---|
| **Refresh keeps you logged in** | signed session token + remembered page (no more bounce to the login page) |
| **Groq models fixed** | retired `llama-3.x` names are auto-mapped to `openai/gpt-oss-*`; falls back to another live model if one fails / is rate-limited |
| **RAG is automatic** | the policy index is built/loaded on every server start. No ingest step, ever. Falls back to keyword (BM25) search if no embedding model can load, so answers always come from your policies |
| **Render ready** | `render.yaml`, `$PORT`, health check, light dependencies (fits the free 512 MB instance) |
| **Email works on Render** | Brevo / Resend over HTTPS (Render free blocks SMTP). Gmail-SMTP still works locally |
| **Responsive** | phone · tablet · laptop · large monitor (same design, scales to the screen) |

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env        # put your GROQ_API_KEY in it
python main.py              # → http://127.0.0.1:8001
```
Demo logins: `S001 / pass123` (student) · `A001 / admin123` (admin).

## Deploy on Render
1. Push this folder to GitHub.
2. Render → **New + → Blueprint** → choose the repo (uses `render.yaml`).
   *(Manual: Web Service · Build `pip install -r requirements.txt && python tools/ingest_policies.py --warmup` · Start `uvicorn api:app --host 0.0.0.0 --port $PORT`)*
3. Set the environment values Render asks for: `GROQ_API_KEY` (required) and, for email, `BREVO_API_KEY` + `EMAIL_FROM_ADDRESS`.
4. Open the URL. **Tools → Health** should show *RAG ready* and *Email Provider*.

### Email setup (Brevo, free)
Brevo → *Senders & IP* → add + verify your sender address → *SMTP & API* → create an **API key** →
put it in `BREVO_API_KEY`, and the verified address in `EMAIL_FROM_ADDRESS`. Test it from **Tools → Email**.

### Render FREE plan – two things to know
* **It sleeps after ~15 min idle** – the first visit takes up to a minute; the page shows "Server is waking up…" and then continues by itself.
* **Its disk is temporary** – students/tickets/history added at runtime are reset on every restart/redeploy (demo data comes back). To keep data: paid plan + a Disk (see the commented lines in `render.yaml`) and `DB_PATH=/var/data/campus.db`.
  The policy index is **not** affected – it is rebuilt automatically on every start.

## How the RAG works (no manual step)
`data/policies/*.txt|pdf` → chunks → embeddings (`all-MiniLM-L6-v2` via fastembed/ONNX) → FAISS.
At build time `tools/ingest_policies.py --warmup` downloads the model and saves the index; at every start `rag.py`
loads it (or rebuilds if a policy file changed). To add/edit a policy just change the files and redeploy/restart.
The *Tools → Ingest* button still exists but is optional.

## Tests
```bash
pytest tests -v
```
