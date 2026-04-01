# backend/llm/groq_client.py
"""
groq_client.py — Groq LLM client (text + vision).

FIXES:
- GROQ_API_KEY and HEADERS are now read dynamically on every call,
  not frozen at import time.  This means setting the key in .env or the
  shell environment always works, even if the module was imported before
  the key was present.
- load_dotenv() now uses find_dotenv(usecwd=True) so it reliably finds
  the project's .env regardless of the working directory.
- voice_handler.py gets the same treatment (it also froze the key).
"""

import os
import time
import requests
from dotenv import load_dotenv, find_dotenv

# ── Load .env aggressively ────────────────────────────────────────────
# find_dotenv searches upward from cwd; override=True means an already-
# set env var is updated when the .env value differs.
_dotenv_path = find_dotenv(usecwd=True)
load_dotenv(_dotenv_path if _dotenv_path else ".env", override=True)

# ── Constants (not the key — that's always read fresh) ───────────────
MODEL_TEXT   = "llama-3.1-8b-instant"
MODEL_VISION = "meta-llama/llama-4-scout-17b-16e-instruct"
URL          = "https://api.groq.com/openai/v1/chat/completions"

MAX_RETRIES  = 2
TIMEOUT      = 45
MAX_TOKENS   = 1024
MAX_HISTORY  = 12


# ── Key + header helpers ─────────────────────────────────────────────

def _get_key() -> str:
    """Read GROQ_API_KEY fresh from the environment every time."""
    return os.environ.get("GROQ_API_KEY", "").strip()


def _get_headers() -> dict:
    """Build Authorization header with the current key."""
    return {
        "Authorization": f"Bearer {_get_key()}",
        "Content-Type": "application/json",
    }


# ── Vision detector ──────────────────────────────────────────────────

def _is_vision(messages) -> bool:
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


# ── Message sanitizer ────────────────────────────────────────────────

def _sanitize(messages) -> list:
    out = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role    = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            fixed = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    fixed.append({"type": "text", "text": str(part.get("text", ""))})
                elif part.get("type") == "image_url":
                    img = part.get("image_url", "")
                    url = img if isinstance(img, str) else img.get("url", "")
                    if url:
                        fixed.append({"type": "image_url", "image_url": {"url": url}})
            out.append({"role": role, "content": fixed or str(content)})
        else:
            out.append({"role": role, "content": str(content) if content else ""})
    return out


# ── Core HTTP call ───────────────────────────────────────────────────

def _call(payload: dict):
    """
    POST to Groq.  Headers are rebuilt on every attempt so a key set
    after import is always picked up.
    """
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = requests.post(
                URL,
                headers=_get_headers(),   # ← fresh headers each attempt
                json=payload,
                timeout=TIMEOUT,
            )
            if r.status_code == 200:
                data = r.json()
                return data["choices"][0]["message"]["content"]
            print(f"Groq HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(1)
        except requests.Timeout:
            print(f"Groq timeout (attempt {attempt + 1})")
            time.sleep(1)
        except Exception as e:
            print("Groq error:", e)
            return None
    return None


# ── Public API ───────────────────────────────────────────────────────

def generate_response(prompt: str) -> str:
    key = _get_key()
    if not key:
        return "⚠️ GROQ_API_KEY not set. Add it to your .env file or environment."
    result = _call({
        "model": MODEL_TEXT,
        "messages": [{"role": "user", "content": str(prompt)}],
        "temperature": 0.5,
        "max_tokens": MAX_TOKENS,
    })
    return result.strip() if result else "⚠️ LLM error. Check your GROQ_API_KEY."


def generate_chat_response(messages: list) -> str:
    key = _get_key()
    if not key:
        return "⚠️ GROQ_API_KEY not set. Add it to your .env file or environment."

    if not isinstance(messages, list):
        messages = [{"role": "user", "content": str(messages)}]

    messages = messages[-MAX_HISTORY:]
    is_v     = _is_vision(messages)

    result = _call({
        "model":       MODEL_VISION if is_v else MODEL_TEXT,
        "messages":    _sanitize(messages),
        "temperature": 0.35,
        "max_tokens":  MAX_TOKENS,
    })
    return result.strip() if result else ""