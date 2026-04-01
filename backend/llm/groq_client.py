# backend/llm/groq_client.py
"""
groq_client.py — Groq LLM client (text + vision).
Import: from backend.llm.groq_client import generate_chat_response
"""

import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL_TEXT   = "llama-3.1-8b-instant"
MODEL_VISION = "meta-llama/llama-4-scout-17b-16e-instruct"
URL          = "https://api.groq.com/openai/v1/chat/completions"
HEADERS      = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
MAX_RETRIES  = 2
TIMEOUT      = 45
MAX_TOKENS   = 1024
MAX_HISTORY  = 12


def _is_vision(messages):
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def _sanitize(messages):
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


def _call(payload):
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = requests.post(URL, headers=HEADERS, json=payload, timeout=TIMEOUT)
            if r.status_code == 200:
                data = r.json()
                return data["choices"][0]["message"]["content"]
            print(f"Groq HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(1)
        except requests.Timeout:
            print(f"Groq timeout attempt {attempt + 1}")
            time.sleep(1)
        except Exception as e:
            print("Groq error:", e)
            return None
    return None


def generate_response(prompt: str) -> str:
    if not GROQ_API_KEY:
        return "⚠️ GROQ_API_KEY not set."
    result = _call({
        "model": MODEL_TEXT,
        "messages": [{"role": "user", "content": str(prompt)}],
        "temperature": 0.5,
        "max_tokens": MAX_TOKENS,
    })
    return result.strip() if result else "⚠️ LLM error."


def generate_chat_response(messages: list) -> str:
    if not GROQ_API_KEY:
        return "⚠️ GROQ_API_KEY not set."
    if not isinstance(messages, list):
        messages = [{"role": "user", "content": str(messages)}]
    messages = messages[-MAX_HISTORY:]
    is_v = _is_vision(messages)
    result = _call({
        "model": MODEL_VISION if is_v else MODEL_TEXT,
        "messages": _sanitize(messages),
        "temperature": 0.35,
        "max_tokens": MAX_TOKENS,
    })
    return result.strip() if result else "⚠️ LLM could not generate a response."