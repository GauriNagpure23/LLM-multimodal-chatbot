# backend/core/chat_history_manager.py

import uuid
import os
from database.db_manager import get_connection

# ================= CONFIG =================
UPLOAD_DIR = "uploads"


# ==========================================================
# 🧠 SESSION MANAGEMENT
# ==========================================================
def create_session(user_id, title="New Chat"):
    session_id = str(uuid.uuid4())

    try:
        conn = get_connection("sessions")
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO sessions (session_id, user_id, title)
            VALUES (?, ?, ?)
        """, (session_id, user_id, str(title)))

        conn.commit()
        print("✅ Session created:", session_id)

    except Exception as e:
        print("❌ Session create error:", e)

    finally:
        conn.close()

    return session_id


def get_sessions(user_id):
    conn = get_connection("sessions")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT session_id, title
        FROM sessions
        WHERE user_id = ?
        ORDER BY created_at DESC
    """, (user_id,))

    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "session_id": str(r["session_id"]) if "session_id" in r.keys() else "",
            "title": str(r["title"]) if "title" in r.keys() else ""
        }
        for r in rows
    ]


def update_session_title(session_id, user_id, title):
    if not title:
        return

    try:
        conn = get_connection("sessions")
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE sessions
            SET title = ?
            WHERE session_id = ? AND user_id = ?
        """, (str(title), session_id, user_id))

        conn.commit()
        print("✅ Title updated")

    except Exception as e:
        print("❌ Title update error:", e)

    finally:
        conn.close()


# ==========================================================
# 💬 MESSAGE MANAGEMENT
# ==========================================================
def save_message(session_id, user_id, role, content):
    if content is None:
        return

    try:
        conn = get_connection("chats")
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO messages (session_id, user_id, role, content)
            VALUES (?, ?, ?, ?)
        """, (session_id, user_id, str(role), str(content)))

        conn.commit()
        print("✅ Message stored")

    except Exception as e:
        print("❌ Message save error:", e)

    finally:
        conn.close()


def get_chat_history(session_id, user_id):
    conn = get_connection("chats")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT role, content
        FROM messages
        WHERE session_id = ? AND user_id = ?
        ORDER BY id ASC
    """, (session_id, user_id))

    rows = cursor.fetchall()
    conn.close()

    def _safe(val):
        if val is None:
            return ""
        if not isinstance(val, str):
            return str(val)
        return val

    return [
        {
            "role": _safe(r["role"]) if "role" in r.keys() else "",
            "content": _safe(r["content"]) if "content" in r.keys() else ""
        }
        for r in rows if "content" in r.keys() and r["content"] is not None
    ]


def get_last_messages(session_id, user_id, limit=6):
    conn = get_connection("chats")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT role, content
        FROM messages
        WHERE session_id = ? AND user_id = ?
        ORDER BY id DESC
        LIMIT ?
    """, (session_id, user_id, limit))

    rows = cursor.fetchall()
    conn.close()

    def _safe(val):
        if val is None:
            return ""
        if not isinstance(val, str):
            return str(val)
        return val

    return [
        {
            "role": _safe(r["role"]) if "role" in r.keys() else "",
            "content": _safe(r["content"]) if "content" in r.keys() else ""
        }
        for r in reversed(rows)
        if "content" in r.keys() and r["content"] is not None
    ]


# ==========================================================
# 🧾 SUMMARY MANAGEMENT
# ==========================================================
def save_summary(session_id, user_id, summary_question: str, summary_answer: str):

    if not summary_question or not summary_answer:
        return

    try:
        conn = get_connection("chats")
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO summaries (session_id, user_id, summary_question, summary_answer)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary_question = excluded.summary_question,
                summary_answer = excluded.summary_answer,
                created_at = CURRENT_TIMESTAMP
        """, (
            session_id,
            user_id,
            str(summary_question),
            str(summary_answer)
        ))

        conn.commit()
        print("✅ Summary stored")

    except Exception as e:
        print("❌ Summary save error:", e)

    finally:
        conn.close()


# ==========================================================
# 🗑️ DELETE SESSION
# ==========================================================
def delete_session(session_id, user_id):
    try:
        conn = get_connection("chats")
        cursor = conn.cursor()

        cursor.execute(
            "DELETE FROM messages WHERE session_id=? AND user_id=?",
            (session_id, user_id)
        )

        cursor.execute(
            "DELETE FROM summaries WHERE session_id=? AND user_id=?",
            (session_id, user_id)
        )

        cursor.execute("""
            SELECT file_path FROM file_memory
            WHERE session_id=? AND user_id=?
        """, (session_id, user_id))

        file_paths = cursor.fetchall()

        for row in file_paths:
            path = row["file_path"] if "file_path" in row.keys() else None
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass

        cursor.execute(
            "DELETE FROM file_memory WHERE session_id=? AND user_id=?",
            (session_id, user_id)
        )

        conn.commit()
        print("✅ Session data deleted")

    except Exception as e:
        print("❌ Delete session error:", e)

    finally:
        conn.close()

    # delete session entry
    try:
        conn = get_connection("sessions")
        cursor = conn.cursor()

        cursor.execute(
            "DELETE FROM sessions WHERE session_id=? AND user_id=?",
            (session_id, user_id)
        )

        conn.commit()
        print("✅ Session removed")

    except Exception as e:
        print("❌ Session delete error:", e)

    finally:
        conn.close()


# ==========================================================
# 📁 FILE MEMORY
# ==========================================================
def save_file_memory(session_id, user_id, filename, content):
    if not filename or content is None:
        return

    session_folder = os.path.join(UPLOAD_DIR, str(user_id), str(session_id))
    os.makedirs(session_folder, exist_ok=True)

    file_path = os.path.join(session_folder, str(filename))

    try:
        with open(file_path, "wb") as f:
            f.write(content)
    except Exception as e:
        print("❌ File save error:", e)
        return

    try:
        conn = get_connection("chats")
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id FROM file_memory
            WHERE session_id=? AND user_id=? AND filename=?
        """, (session_id, user_id, filename))

        existing = cursor.fetchone()

        if existing:
            existing_id = existing["id"] if "id" in existing.keys() else None
            if existing_id:
                cursor.execute("""
                    UPDATE file_memory
                    SET file_path=?, created_at=CURRENT_TIMESTAMP
                    WHERE id=?
                """, (file_path, existing_id))
        else:
            file_id = str(uuid.uuid4())

            cursor.execute("""
                INSERT INTO file_memory (id, session_id, user_id, filename, file_path)
                VALUES (?, ?, ?, ?, ?)
            """, (file_id, session_id, user_id, filename, file_path))

        conn.commit()
        print("✅ File memory stored")

    except Exception as e:
        print("❌ File memory DB error:", e)

    finally:
        conn.close()


def get_file_memory(session_id, user_id):
    conn = get_connection("chats")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT filename, file_path
        FROM file_memory
        WHERE session_id = ? AND user_id = ?
        ORDER BY created_at ASC
    """, (session_id, user_id))

    rows = cursor.fetchall()
    conn.close()

    valid_files = []

    for r in rows:
        filename = r["filename"] if "filename" in r.keys() else None
        path = r["file_path"] if "file_path" in r.keys() else None

        if path and os.path.exists(path):
            valid_files.append({
                "filename": str(filename),
                "file_path": path
            })

    return valid_files