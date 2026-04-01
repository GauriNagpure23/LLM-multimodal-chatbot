# backend/core/standalone_manager.py
"""
standalone_manager.py — Hybrid memory via standalone questions.

How it works
------------
After EVERY Q&A turn (Chat / QnA / NL2SQL):
1. All previous standalone entries for this session are fetched.
2. A new standalone question is generated that incorporates the FULL
   conversation history summarised from those entries PLUS the current turn.
3. The new entry is stored in standalone.db → standalone_memory table.

When the NEXT question arrives the caller loads the accumulated summary via
`get_standalone_context()` and prepends it to the LLM prompt.

FIXES in this version
---------------------
- Robust JSON parsing: handles LLM returning an error string instead of JSON
  (was crashing with "Expecting value: line 1 column 1 (char 0)").
- Multiple extraction strategies so we never crash even on malformed LLM output.
- save_standalone_entry prints a clear success message on persist.
"""

import json
import re

from database.db_manager import get_connection, get_username_by_id


# ── READ helpers ─────────────────────────────────────────────────────────────

def get_standalone_entries(session_id: str) -> list:
    """Return all standalone entries for a session, oldest first."""
    try:
        conn = get_connection("standalone")
        rows = conn.execute(
            """SELECT username, session_id, standalone_question,
                      standalone_answer, mode, created_at
               FROM standalone_memory
               WHERE session_id = ?
               ORDER BY id ASC""",
            (session_id,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        print(f"⚠️ get_standalone_entries error: {e}")
        return []


def get_standalone_context(session_id: str) -> str:
    """
    Build a compact memory string from all previous standalone entries.
    Prepended to the LLM system prompt so the model never forgets.
    Returns an empty string if no entries exist.
    """
    entries = get_standalone_entries(session_id)
    if not entries:
        return ""
    lines = ["=== Previous conversation memory (standalone summaries) ==="]
    for i, e in enumerate(entries, 1):
        lines.append(
            f"[{i}] Q: {e['standalone_question']}\n"
            f"     A: {e['standalone_answer']}"
        )
    return "\n".join(lines)


# ── WRITE helper ─────────────────────────────────────────────────────────────

def save_standalone_entry(
    user_id: str,
    session_id: str,
    standalone_question: str,
    standalone_answer: str,
    mode: str = "Chat",
) -> None:
    """Persist one standalone Q&A pair."""
    try:
        username = get_username_by_id(user_id) or user_id
        conn = get_connection("standalone")
        conn.execute(
            """INSERT INTO standalone_memory
               (username, session_id, standalone_question, standalone_answer, mode)
               VALUES (?, ?, ?, ?, ?)""",
            (username, session_id, standalone_question, standalone_answer, mode),
        )
        conn.commit()
        conn.close()
        print(f"✅ Standalone saved for session {session_id[:8]}… user={username}")
    except Exception as e:
        print(f"⚠️ save_standalone_entry error: {e}")


# ── JSON extraction helper ────────────────────────────────────────────────────

def _extract_json(raw: str) -> dict:
    """
    Try multiple strategies to extract a JSON object from an LLM response.

    Returns a dict with 'standalone_question' and/or 'standalone_answer'
    keys, or an empty dict if extraction fails completely.

    Strategies (tried in order):
      1. Direct json.loads after stripping markdown fences.
      2. Regex scan for the first {...} block.
      3. Return {} so the caller falls back to the raw question/answer.
    """
    if not raw or not isinstance(raw, str):
        return {}

    # ── Strategy 1: strip markdown fences then parse ──────────────────
    clean = raw.strip()
    # Remove ```json ... ``` or ``` ... ``` fences
    clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*```$", "", clean)
    clean = clean.strip()

    try:
        data = json.loads(clean)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    # ── Strategy 2: find first JSON object in the string ─────────────
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    # ── Strategy 3: nothing worked ────────────────────────────────────
    return {}


# ── MAIN function ─────────────────────────────────────────────────────────────

def generate_and_store_standalone(
    user_id: str,
    session_id: str,
    current_question: str,
    current_answer: str,
    mode: str = "Chat",
    llm_fn=None,  # callable: messages → str
) -> dict:
    """
    Generate a standalone question that captures the FULL conversation context
    (all previous standalone entries + current turn), store it, and return it.

    Parameters
    ----------
    user_id          : authenticated user's UUID
    session_id       : current chat session UUID
    current_question : the user's latest question (raw)
    current_answer   : the assistant's latest answer
    mode             : "Chat" | "QnA" | "NL2SQL"
    llm_fn           : the LLM callable (generate_chat_response).
                       If None, falls back to a simple heuristic.

    Returns
    -------
    dict with keys: standalone_question, standalone_answer
    """
    # ── 1. Defaults (used if LLM fails) ──────────────────────────────
    sq  = current_question
    ans = (current_answer or "")[:300]

    # ── 2. Guard: skip LLM generation if answer itself is an error ───
    error_indicators = [
        "groq_api_key not set",
        "⚠️ groq",
        "llm could not",
        "llm error",
    ]
    answer_lower = (current_answer or "").lower()
    if any(ind in answer_lower for ind in error_indicators):
        save_standalone_entry(user_id, session_id, sq, ans, mode)
        return {"standalone_question": sq, "standalone_answer": ans}

    # ── 3. Build history summary ──────────────────────────────────────
    prev_entries = get_standalone_entries(session_id)
    history_summary = ""
    if prev_entries:
        lines = []
        for i, e in enumerate(prev_entries, 1):
            lines.append(
                f"Turn {i} — Q: {e['standalone_question']}\n"
                f"           A: {e['standalone_answer']}"
            )
        history_summary = "\n".join(lines)

    history_block = (
        f"\n\nConversation history so far (as standalone summaries):\n{history_summary}"
        if history_summary else ""
    )

    # ── 4. Build LLM prompt ───────────────────────────────────────────
    prompt = (
        f"You are a memory assistant. Your job is to compress a multi-turn "
        f"conversation into a single self-contained question and answer pair "
        f"that captures ALL knowledge from the conversation so far."
        f"{history_block}\n\n"
        f"Latest turn:\n"
        f"User: {current_question}\n"
        f"Assistant: {current_answer}\n\n"
        f"Produce a single standalone question that integrates ALL the above "
        f"context (previous turns + latest turn) so it can be understood with "
        f"no prior context. Then write a concise 2-3 sentence answer summary "
        f"that covers the key facts from the ENTIRE conversation.\n\n"
        f"Respond ONLY with valid JSON (no markdown fences, no extra text):\n"
        f'{{"standalone_question": "...", "standalone_answer": "..."}}'
    )

    # ── 5. Call LLM ──────────────────────────────────────────────────
    if llm_fn:
        try:
            raw = llm_fn([{"role": "user", "content": prompt}])
            if raw:
                data = _extract_json(raw)
                # Only use parsed values if they look real (non-empty strings)
                parsed_q = data.get("standalone_question", "")
                parsed_a = data.get("standalone_answer", "")
                if parsed_q and len(parsed_q.strip()) > 5:
                    sq = parsed_q.strip()
                if parsed_a and len(parsed_a.strip()) > 5:
                    ans = parsed_a.strip()
        except Exception as e:
            print(f"⚠️ Standalone LLM error: {e}")
            # Fall through — sq/ans already set to safe defaults above

    # ── 6. Persist ───────────────────────────────────────────────────
    save_standalone_entry(user_id, session_id, sq, ans, mode)

    return {"standalone_question": sq, "standalone_answer": ans}