"""
auth.py – tiny signed session tokens (v7.1)

Lets the browser stay logged in after a page refresh:
  login  → server returns a signed token → browser keeps it in localStorage
  reload → browser sends it to /auth/me → server confirms who it is

Token = base64url("<id>|<type>|<expiry>") + "." + HMAC-SHA256 signature.
No extra libraries. Set SECRET_KEY in the environment (Render can generate one);
if it is missing a stable key is derived from the Groq key so logins survive restarts.
"""
import base64
import hashlib
import hmac
import time
from typing import Optional, Tuple

from config import cfg


def _secret() -> bytes:
    if cfg.SECRET_KEY:
        return cfg.SECRET_KEY.encode()
    if cfg.GROQ_API_KEY:
        return hashlib.sha256(("campusai-session|" + cfg.GROQ_API_KEY).encode()).digest()
    return b"campusai-dev-secret-change-me"


def _sign(payload: bytes) -> str:
    return hmac.new(_secret(), payload, hashlib.sha256).hexdigest()


def create_token(user_id: str, user_type: str, hours: Optional[int] = None) -> str:
    exp = int(time.time() + 3600 * (hours or cfg.SESSION_HOURS))
    payload = f"{user_id}|{user_type}|{exp}".encode()
    return base64.urlsafe_b64encode(payload).decode().rstrip("=") + "." + _sign(payload)


def verify_token(token: str) -> Optional[Tuple[str, str]]:
    """Return (user_id, user_type) if the token is genuine and not expired, else None."""
    try:
        body, sig = (token or "").split(".", 1)
        payload = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        if not hmac.compare_digest(sig, _sign(payload)):
            return None
        uid, utype, exp = payload.decode().rsplit("|", 2)
        if int(exp) < time.time():
            return None
        return uid, utype
    except Exception:
        return None
