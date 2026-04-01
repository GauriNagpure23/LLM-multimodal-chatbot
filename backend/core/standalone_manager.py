# backend/core/standalone_manager.py
"""
standalone_manager.py — Hybrid memory via standalone questions.

How it works
------------
After EVERY Q&A turn (Chat / QnA / NL2SQL):

1. All previous standalone entries for this session are fetched.
2. A new standalone question is generated that incorporates the FULL
   conversation history summarised from those entries PLUS the current turn.
3. The new entry (username, session_id, standalone_question, standalone_answer)
   is stored in standalone.db  →  standalone_memory table.

When the NEXT question arrives the caller can load the accumulated
standalone summary via `get_standalone_context()` and prepend it to the
LLM prompt so the model never loses memory — even across very long sessions.
"""

import json
from database.db_manager import get_connection, get_username_by_id


# ──────────────────────────────────────────────────────────────────────────────
# READ helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_standalone_entries(session_id: str) -> list[dict]:
    """Return all standalone entries for a session, oldest first."""
    try:
        conn = get_connection("standalone")
        rows = conn.execute(
            """SELECT username, session_id, standalone_question, standalone_answer,
                      mode, created_at
               FROM standalone_memory
               WHERE session_id = ?
               ORDER BY id ASC""",
            (session_id,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        print(f"⚠️ get_standalone_entries error: {e}")
        return []


def get_standalone_context(session_id: str) -> str:
    """
    Build a compact memory string from all previous standalone entries.
    This is prepended to the LLM system prompt so the model never forgets.
    Returns an empty string if no entries exist.
    """
    entries = get_standalone_entries(session_id)
    if not entries:
        return ""

    lines = ["=== Previous conversation memory (standalone summaries) ==="]
    for i, e in enumerate(entries, 1):
        lines.append(
            f"[{i}] Q: {e['standalone_question']}\n"
            f"    A: {e['standalone_answer']}"
        )
    lines.append("=== End of memory ===")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# WRITE helper
# ──────────────────────────────────────────────────────────────────────────────

def save_standalone_entry(
    user_id: str,
    session_id: str,
    standalone_question: str,
    standalone_answer: str,
    mode: str = "Chat",
):
    """Persist one standalone entry to standalone.db."""
    if not standalone_question or not standalone_answer:
        return
    username = get_username_by_id(user_id)
    try:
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
        print(f"❌ save_standalone_entry error: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# CORE: generate + store
# ──────────────────────────────────────────────────────────────────────────────

def generate_and_store_standalone(
    user_id: str,
    session_id: str,
    current_question: str,
    current_answer: str,
    mode: str = "Chat",
    llm_fn=None,          # callable: messages → str   (generate_chat_response)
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
    llm_fn           : the LLM callable (generate_chat_response). If None,
                       falls back to a simple heuristic.

    Returns
    -------
    dict with keys:
        standalone_question : str
        standalone_answer   : str
    """
    # 1. Load all previous entries for this session
    prev_entries = get_standalone_entries(session_id)

    # 2. Build accumulated history summary text
    history_summary = ""
    if prev_entries:
        lines = []
        for i, e in enumerate(prev_entries, 1):
            lines.append(
                f"Turn {i} — Q: {e['standalone_question']}\n"
                f"         A: {e['standalone_answer']}"
            )
        history_summary = "\n".join(lines)

    # 3. Build the LLM prompt
    history_block = (
        f"\n\nConversation history so far (as standalone summaries):\n{history_summary}"
        if history_summary else ""
    )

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
        f"Respond ONLY with valid JSON (no markdown fences):\n"
        f'{{\"standalone_question\": \"...\", \"standalone_answer\": \"...\"}}'
    )

    sq = current_question
    ans = current_answer[:300]

    # 4. Call LLM
    if llm_fn:
        try:
            raw = llm_fn([{"role": "user", "content": prompt}])
            if raw:
                clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
                data = json.loads(clean)
                sq  = data.get("standalone_question", sq)
                ans = data.get("standalone_answer", ans)
        except Exception as e:
            print(f"⚠️ Standalone LLM error: {e}")

    # 5. Persist
    save_standalone_entry(user_id, session_id, sq, ans, mode)

    return {"standalone_question": sq, "standalone_answer": ans}