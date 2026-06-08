"""
Sharekhan REST client + login flow (shareconnect SDK).

This handles authentication and read-only data (instrument master, etc.). It
deliberately exposes NO order-placing helpers.

The Sharekhan login is a browser-redirect flow:
  1. We build a login URL and you open it, log in, and approve.
  2. Sharekhan redirects back with a `request_token` in the URL.
  3. You paste that token here; we exchange it for an `access_token`.
  4. The access_token is what the WebSocket feed uses.

Credentials are read from config/.env (never hard-coded). See config/.env.example.
"""
from __future__ import annotations

import os
from pathlib import Path

_ENV = Path(__file__).resolve().parents[1] / "config" / ".env"


def load_env() -> dict:
    """Minimal .env reader (avoids an extra dependency)."""
    env = {}
    if _ENV.exists():
        for line in _ENV.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    # environment variables override the file
    for k in ("SHAREKHAN_API_KEY", "SHAREKHAN_SECRET_KEY", "SHAREKHAN_VENDOR_KEY", "SHAREKHAN_VERSION_ID"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def interactive_login() -> str:
    """
    Walk the user through the login redirect and return an access_token.
    Run this once per session (tokens expire daily).
    """
    from SharekhanApi.sharekhanConnect import SharekhanConnect  # type: ignore

    env = load_env()
    api_key = env.get("SHAREKHAN_API_KEY")
    secret = env.get("SHAREKHAN_SECRET_KEY")
    vendor = env.get("SHAREKHAN_VENDOR_KEY", "")
    version_id = env.get("SHAREKHAN_VERSION_ID", "")
    if not api_key or not secret:
        raise RuntimeError("Set SHAREKHAN_API_KEY and SHAREKHAN_SECRET_KEY in config/.env")

    login = SharekhanConnect(api_key)
    url = login.login_url(vendor_key=vendor, version_id=version_id) if version_id \
        else login.login_url(vendor_key=vendor)
    print("\n1. Open this URL, log in, and approve:\n   ", url)
    print("2. After redirect, copy the 'request_token' from the URL.")
    request_token = input("3. Paste request_token here > ").strip()

    if version_id:
        session = login.generate_session(request_token, secret)
        access_token = login.get_access_token(api_key, session, state=None, versionId=version_id)
    else:
        session = login.generate_session_without_versionId(request_token, secret)
        access_token = login.get_access_token(api_key, session, state=None)

    print("   Access token obtained.")
    return access_token
