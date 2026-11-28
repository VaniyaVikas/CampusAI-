"""
tools/email_tool.py  (v7.1)

Email now works on Render too.

WHY: Render's FREE web services block outbound SMTP ports (25 / 465 / 587), so Gmail-SMTP
     simply times out there.  Email APIs use normal HTTPS (port 443), which is never blocked.

PROVIDERS  (EMAIL_PROVIDER=auto picks the first one that is configured)
  1. Brevo   – set BREVO_API_KEY (+ EMAIL_FROM_ADDRESS = a sender you verified in Brevo)
               free plan ~300 emails/day, no domain needed
  2. Resend  – set RESEND_API_KEY (+ EMAIL_FROM_ADDRESS on a domain you verified in Resend)
  3. SMTP    – SMTP_USER / SMTP_PASS (Gmail app-password).  Works locally and on paid Render.

Public API (unchanged):  send_email(to, subject, body) -> bool
New:                     send_email_detailed(...) -> (ok, provider, message)
                         active_provider() -> "brevo" | "resend" | "smtp" | "none"
"""
import asyncio
import logging
import re
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Tuple

import aiosmtplib
import httpx
from config import cfg

logger = logging.getLogger(__name__)


def _is_valid_email(address: str) -> bool:
    return bool(re.match(r"[^@\s]+@[^@\s]+\.[^@\s]+$", (address or "").strip()))


def _sender_address() -> str:
    return (cfg.EMAIL_FROM_ADDRESS or cfg.SMTP_USER or "").strip()


# ── Provider selection ───────────────────────────────────────────────────────
def active_provider() -> str:
    pref = (cfg.EMAIL_PROVIDER or "auto").strip().lower()
    configured = {
        "brevo":  bool(cfg.BREVO_API_KEY and _sender_address()),
        "resend": bool(cfg.RESEND_API_KEY and _sender_address()),
        "smtp":   bool(cfg.SMTP_USER and cfg.SMTP_PASS),
    }
    if pref in configured:
        return pref if configured[pref] else "none"
    for name in ("brevo", "resend", "smtp"):       # auto
        if configured[name]:
            return name
    return "none"


# ── Providers ────────────────────────────────────────────────────────────────
def _send_brevo(to: str, subject: str, body: str) -> Tuple[bool, str]:
    r = httpx.post(
        "https://api.brevo.com/v3/smtp/email",
        headers={"api-key": cfg.BREVO_API_KEY, "accept": "application/json",
                 "content-type": "application/json"},
        json={"sender": {"name": cfg.EMAIL_FROM, "email": _sender_address()},
              "to": [{"email": to}], "subject": subject, "textContent": body},
        timeout=20,
    )
    if r.status_code in (200, 201, 202):
        return True, "sent via Brevo"
    return False, f"Brevo error {r.status_code}: {r.text[:200]}"


def _send_resend(to: str, subject: str, body: str) -> Tuple[bool, str]:
    r = httpx.post(
        "https://api.resend.com/emails",
        headers={"Authorization": f"Bearer {cfg.RESEND_API_KEY}", "Content-Type": "application/json"},
        json={"from": f"{cfg.EMAIL_FROM} <{_sender_address()}>", "to": [to],
              "subject": subject, "text": body},
        timeout=20,
    )
    if r.status_code in (200, 201, 202):
        return True, "sent via Resend"
    return False, f"Resend error {r.status_code}: {r.text[:200]}"


async def send_email_async(to: str, subject: str, body: str) -> bool:
    """SMTP sender (kept for backwards compatibility)."""
    if not cfg.SMTP_USER or not cfg.SMTP_PASS:
        logger.info("[EmailTool] SMTP credentials not configured — skipping send.")
        return False
    if not _is_valid_email(to):
        logger.warning(f"[EmailTool] Invalid recipient address: {to!r}")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"{cfg.EMAIL_FROM} <{_sender_address()}>"
    msg["To"] = to
    msg.attach(MIMEText(body, "plain", "utf-8"))
    await aiosmtplib.send(
        msg, hostname=cfg.SMTP_HOST, port=cfg.SMTP_PORT,
        username=cfg.SMTP_USER, password=cfg.SMTP_PASS, start_tls=True, timeout=20,
    )
    logger.info(f"[EmailTool] SMTP email sent to {to}")
    return True


def _send_smtp(to: str, subject: str, body: str) -> Tuple[bool, str]:
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        ok = loop.run_until_complete(send_email_async(to, subject, body))
        return ok, "sent via SMTP" if ok else "SMTP not configured"
    except Exception as e:
        hint = ""
        if "timed out" in str(e).lower() or isinstance(e, (TimeoutError, asyncio.TimeoutError)):
            hint = " (Render FREE plan blocks SMTP ports - use BREVO_API_KEY instead)"
        return False, f"SMTP error: {type(e).__name__}: {str(e)[:150]}{hint}"
    finally:
        loop.close()


# ── Public API ───────────────────────────────────────────────────────────────
def send_email_detailed(to: str, subject: str, body: str) -> Tuple[bool, str, str]:
    """Send one email. Returns (ok, provider, human-readable message). Never raises."""
    to = (to or "").strip()
    if not _is_valid_email(to):
        return False, "none", f"Invalid recipient address: {to!r}"
    provider = active_provider()
    if provider == "none":
        return False, "none", ("Email is not configured. Set BREVO_API_KEY + EMAIL_FROM_ADDRESS "
                               "(recommended on Render) or SMTP_USER + SMTP_PASS.")
    try:
        if provider == "brevo":
            ok, msg = _send_brevo(to, subject, body)
        elif provider == "resend":
            ok, msg = _send_resend(to, subject, body)
        else:
            ok, msg = _send_smtp(to, subject, body)
    except Exception as e:
        ok, msg = False, f"{provider} error: {type(e).__name__}: {str(e)[:150]}"
    (logger.info if ok else logger.warning)(f"[EmailTool] {to}: {msg}")
    return ok, provider, msg


def send_email(to: str, subject: str, body: str) -> bool:
    """Synchronous wrapper - safe to call from threads / the FastAPI executor."""
    return send_email_detailed(to, subject, body)[0]
