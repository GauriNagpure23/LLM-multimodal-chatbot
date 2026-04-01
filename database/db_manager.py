# database/db_manager.py
import sqlite3
import os
import uuid
import bcrypt


def get_project_root():
    current = os.path.abspath(os.path.dirname(__file__))
    for _ in range(10):
        if os.path.exists(os.path.join(current, "frontend")) and \
           os.path.exists(os.path.join(current, "backend")):
            return current
        current = os.path.dirname(current)
    # Fallback: use current file's parent-parent
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


BASE_DIR = get_project_root()
DB_DIR = os.path.join(BASE_DIR, "db_files")
os.makedirs(DB_DIR, exist_ok=True)

USERS_DB = os.path.join(DB_DIR, "users.db")
SESSIONS_DB = os.path.join(DB_DIR, "sessions.db")
CHATS_DB = os.path.join(DB_DIR, "chats.db")
STANDALONE_DB = os.path.join(DB_DIR, "standalone.db")  # NEW


def get_connection(db_name: str = "users"):
    db_map = {
        "users": USERS_DB,
        "sessions": SESSIONS_DB,
        "chats": CHATS_DB,
        "standalone": STANDALONE_DB,   # NEW
    }
    if db_name not in db_map:
        raise ValueError("Invalid db_name. Use: users | sessions | chats | standalone")
    conn = sqlite3.connect(db_map[db_name], check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_all_dbs():
    """Fast init — only creates tables if they don't exist. No model loading here."""

    # ── Users ──────────────────────────────────────────────────────
    conn = get_connection("users")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id   TEXT PRIMARY KEY,
        username  TEXT UNIQUE NOT NULL,
        email     TEXT UNIQUE,
        password_hash TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.commit()
    conn.close()

    # ── Sessions ───────────────────────────────────────────────────
    conn = get_connection("sessions")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        user_id    TEXT NOT NULL,
        title      TEXT DEFAULT 'New Chat',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sess_user ON sessions(user_id)")
    conn.commit()
    conn.close()

    # ── Chats ──────────────────────────────────────────────────────
    conn = get_connection("chats")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS messages (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        user_id    TEXT NOT NULL,
        role       TEXT NOT NULL,
        content    TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_msg_sess ON messages(session_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_msg_user ON messages(user_id)")

    conn.execute("""
    CREATE TABLE IF NOT EXISTS summaries (
        session_id       TEXT PRIMARY KEY,
        user_id          TEXT,
        summary_question TEXT,
        summary_answer   TEXT,
        created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    conn.execute("""
    CREATE TABLE IF NOT EXISTS file_memory (
        id         TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        user_id    TEXT NOT NULL,
        filename   TEXT NOT NULL,
        file_path  TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_fm_sess ON file_memory(session_id)")
    conn.commit()
    conn.close()

    # ── Standalone (NEW) ───────────────────────────────────────────
    conn = get_connection("standalone")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS standalone_memory (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        username            TEXT NOT NULL,
        session_id          TEXT NOT NULL,
        standalone_question TEXT NOT NULL,
        standalone_answer   TEXT NOT NULL,
        mode                TEXT DEFAULT 'Chat',
        created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sa_sess ON standalone_memory(session_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sa_user ON standalone_memory(username)")
    conn.commit()
    conn.close()


def create_user(username, password, email=None):
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    user_id = str(uuid.uuid4())
    try:
        conn = get_connection("users")
        conn.execute(
            "INSERT INTO users (user_id, username, email, password_hash) VALUES (?,?,?,?)",
            (user_id, username, email, hashed)
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print("create_user error:", e)
        return False


def validate_user(username, password):
    conn = get_connection("users")
    row = conn.execute(
        "SELECT user_id, password_hash FROM users WHERE username=?", (username,)
    ).fetchone()
    conn.close()
    if row and bcrypt.checkpw(password.encode(), row["password_hash"].encode()):
        return row["user_id"]
    return None


def get_username_by_id(user_id: str) -> str:
    """Resolve user_id → username (needed for standalone storage)."""
    try:
        conn = get_connection("users")
        row = conn.execute(
            "SELECT username FROM users WHERE user_id=?", (user_id,)
        ).fetchone()
        conn.close()
        return row["username"] if row else user_id
    except Exception:
        return user_id