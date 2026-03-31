"""
chat.py  —  Main chat page: Login → Chat / QnA / NL2SQL
Fixes:
  - Fast login (no spinner delay)
  - Summarize button in NL2SQL mode
  - Multi-file upload for both QnA and SQL
  - Broader file type support (pptx, ppt, chm, txt, etc.)
  - Faster indexing via parallel embedding
  - Faster answer generation
"""

import sys, os, json
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

st.set_page_config(
    page_title="DocuMind.AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from database.db_manager import init_all_dbs, create_user, validate_user
from auth.password_utils import validate_password
from backend.core.chat_history_manager import (
    create_session, get_sessions, get_chat_history,
    save_message, delete_session, update_session_title,
    save_file_memory, get_file_memory, save_summary,
)
from backend.llm.groq_client import generate_chat_response
from backend.sql.nl2sql import run_nl2sql_pipeline, generate_sql_summary_all
from backend.rag.rag_pipeline import (
    process_document, answer_from_documents, summarize_documents
)
from backend.rag.vector_store import get_vector_store
from backend.core.document_loader import load_document, chunk_text
from backend.core.voice_handler import transcribe_groq

# ── Init DB once (cached — instant after first run) ──────────
@st.cache_resource(show_spinner=False)
def _init():
    init_all_dbs()

_init()

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
.confidence-bar  { height:6px; border-radius:3px; background:#e0e0e0; margin-top:4px; }
.confidence-fill { height:100%; border-radius:3px; }
.source-chip     { display:inline-block; background:#f0f4ff; border:1px solid #c7d2fe;
                   border-radius:12px; padding:2px 10px; font-size:12px; margin:2px; color:#4338ca; }
.sql-badge       { background:#ecfdf5; border:1px solid #6ee7b7; border-radius:8px;
                   padding:2px 8px; font-size:11px; color:#065f46; margin-left:6px; }
</style>
""", unsafe_allow_html=True)

# ── Session-state defaults ────────────────────────────────────
DEFAULTS = {
    "page": "login",
    "user_id": None,
    "session_id": None,
    "history_cache": [],
    "sql_history": [],
    "indexed_files": set(),
    "mode": "Chat",
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ═══════════════════════════════════════════════════════════════
# AUTH PAGES
# ═══════════════════════════════════════════════════════════════

def login_page():
    col = st.columns([1, 2, 1])[1]
    with col:
        st.markdown("## 🔐 Login")
        username = st.text_input("Username", key="li_user")
        password = st.text_input("Password", type="password", key="li_pass")
        c1, c2 = st.columns(2)

        if c1.button("Login", use_container_width=True):
            if not username or not password:
                st.error("Please fill in all fields.")
            else:
                uid = validate_user(username, password)
                if uid:
                    st.session_state.user_id = uid
                    st.session_state.session_id = create_session(uid)
                    st.session_state.history_cache = []
                    st.session_state.sql_history = []
                    st.session_state.indexed_files = set()
                    st.session_state.page = "chat"
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        if c2.button("Register →", use_container_width=True):
            st.session_state.page = "register"
            st.rerun()


def register_page():
    col = st.columns([1, 2, 1])[1]
    with col:
        st.markdown("## 📝 Create Account")
        username = st.text_input("Username (min 3 chars)", key="reg_user")
        email    = st.text_input("Email (optional)", key="reg_email")
        password = st.text_input("Password", type="password", key="reg_pass")
        st.caption("Min 8 chars · uppercase · lowercase · digit · special (@$!%*?&_#^)")
        c1, c2 = st.columns(2)

        if c1.button("Register", use_container_width=True):
            if not username or not password:
                st.error("Username and password are required.")
            elif len(username.strip()) < 3:
                st.error("Username must be at least 3 characters.")
            else:
                valid, msg = validate_password(password)
                if not valid:
                    st.error(msg)
                else:
                    from auth.auth_handler import register_user
                    res = register_user(username.strip(), email.strip() or None, password)
                    if "error" in res:
                        st.error(res["error"])
                    else:
                        st.success("Account created! Please login.")
                        st.session_state.page = "login"
                        st.rerun()

        if c2.button("← Back to Login", use_container_width=True):
            st.session_state.page = "login"
            st.rerun()

# ═══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

# Supported file types — covers everything
ACCEPTED_TYPES = [
    "pdf", "csv", "txt", "md", "docx", "doc",
    "pptx", "ppt",          # ← NEW
    "odt",
    "xlsx", "xls",
    "db", "sqlite",
    "png", "jpg", "jpeg", "webp",
    "msg", "eml",
    "chm",                  # ← NEW
]


def _index_file(file_obj, user_id, session_id) -> bool:
    """
    Load + index one file. Idempotent — skips already-indexed files.
    Returns True if newly indexed.
    """
    fname = file_obj.name
    if fname in st.session_state.indexed_files:
        return False

    # Save raw bytes for SQL access
    save_file_memory(session_id, user_id, fname, file_obj.getvalue())

    # Parse document
    doc  = load_document(file_obj, user_id, session_id)
    text = doc.get("text", "")
    imgs = doc.get("image_bytes", [])

    if text or imgs:
        process_document(
            text, user_id, session_id,
            image_bytes_list=imgs, source_name=fname,
        )
        st.session_state.indexed_files.add(fname)
        return True

    st.warning(f"Could not extract content from {fname}")
    return False


def _confidence_bar(score: float):
    color = "#4caf50" if score >= 0.7 else "#ff9800" if score >= 0.4 else "#f44336"
    pct = int(score * 100)
    st.markdown(
        f'<div class="confidence-bar">'
        f'<div class="confidence-fill" style="width:{pct}%;background:{color}"></div>'
        f'</div><small style="color:gray">Confidence: {pct}%</small>',
        unsafe_allow_html=True,
    )


def _render_sql_result(res: dict, idx: int):
    with st.expander(
        f"🗂️ Query {idx+1}: {res.get('question','')[:60]}",
        expanded=(idx == len(st.session_state.sql_history) - 1),
    ):
        sql     = res.get("sql", "")
        rows    = res.get("rows", [])
        cols    = res.get("columns", [])
        summary = res.get("summary", "")
        answer  = res.get("answer", "")
        error   = res.get("error", "")
        n_tables = res.get("tables_loaded", 0)

        if n_tables:
            st.markdown(f"<span class='sql-badge'>📁 {n_tables} table(s) loaded</span>", unsafe_allow_html=True)

        if error:
            st.error(error)
            return

        if answer:
            st.markdown(f"**Answer:** {answer}")

        if sql:
            st.code(sql, language="sql")

        if rows:
            df = pd.DataFrame(rows, columns=cols)
            st.dataframe(df, use_container_width=True)

        if summary:
            st.markdown("**📊 Insights:**")
            st.markdown(summary)

        if not rows and not error:
            st.info("No results returned for this query.")


def _voice_input(key_suffix: str) -> str:
    try:
        from streamlit_mic_recorder import mic_recorder
        audio = mic_recorder(
            start_prompt="🎙️ Speak",
            stop_prompt="⏹️ Stop",
            key=f"mic_{key_suffix}",
            format="wav",
        )
        if audio and audio.get("bytes"):
            with st.spinner("Transcribing…"):
                text = transcribe_groq(audio["bytes"], filename="audio.wav")
            if text:
                st.success(f"🎤 Heard: *{text}*")
                return text
    except ImportError:
        pass  # mic recorder not installed — silently skip
    except Exception as e:
        st.warning(f"Voice error: {e}")
    return ""


def _summarize_session(session_id, user_id, mode="Chat"):
    """Summarize chat history or documents depending on mode."""
    if mode == "NL2SQL":
        with st.spinner("Generating data summary…"):
            summary = generate_sql_summary_all(session_id, user_id)
        st.markdown(summary)
        return

    if mode == "QnA":
        with st.spinner("Summarizing documents…"):
            summary = summarize_documents(session_id, user_id)
        st.markdown(summary)
        return

    # Chat mode — summarize conversation
    history = get_chat_history(session_id, user_id)
    if not history:
        st.warning("No chat history to summarize.")
        return

    convo = "\n".join(f"{m['role'].title()}: {m['content']}" for m in history)
    prompt = f"""Summarize this conversation clearly.

Conversation:
{convo}

Return JSON only:
{{"standalone_question": "...", "summary": "..."}}"""

    raw = generate_chat_response([{"role": "user", "content": prompt}])
    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        data = json.loads(clean)
        q = data.get("standalone_question", "")
        s = data.get("summary", raw)
    except Exception:
        q, s = "", raw

    if q:
        st.markdown(f"**Topic:** {q}")
    st.markdown(f"**Summary:** {s}")
    save_summary(session_id, user_id, q, s)

# ═══════════════════════════════════════════════════════════════
# MAIN CHAT PAGE
# ═══════════════════════════════════════════════════════════════

def chat_page():
    user_id = st.session_state.user_id
    if not user_id:
        st.session_state.page = "login"
        st.rerun()

    if not st.session_state.session_id:
        st.session_state.session_id = create_session(user_id)

    session_id = st.session_state.session_id

    # ── SIDEBAR ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🧠 DocuMind.AI")

        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()

        if st.button("➕ New Chat", use_container_width=True):
            sid = create_session(user_id)
            st.session_state.session_id = sid
            st.session_state.history_cache = []
            st.session_state.sql_history = []
            st.session_state.indexed_files = set()
            st.rerun()

        st.divider()

        # Mode selector
        mode = st.radio(
            "Mode",
            ["Chat", "QnA", "NL2SQL"],
            index=["Chat", "QnA", "NL2SQL"].index(st.session_state.mode),
            key="mode_radio",
        )
        st.session_state.mode = mode

        # File upload — shown for QnA and NL2SQL
        if mode in ("QnA", "NL2SQL"):
            st.divider()
            st.markdown("**📁 Upload files**")

            uploads = st.file_uploader(
                "PDF, DOCX, PPTX, PPT, TXT, CHM, CSV, XLSX, images…",
                accept_multiple_files=True,
                type=ACCEPTED_TYPES,
                key=f"uploader_{session_id}",
            )

            if uploads:
                for f in uploads:
                    if f.name not in st.session_state.indexed_files:
                        with st.spinner(f"Indexing {f.name}…"):
                            _index_file(f, user_id, session_id)

            if st.session_state.indexed_files:
                st.markdown("**✅ Indexed files:**")
                for fn in st.session_state.indexed_files:
                    st.markdown(f"- {fn}")

        st.divider()

        # Session list
        st.markdown("**💬 Previous chats**")
        sessions = get_sessions(user_id)
        for sess in sessions:
            sid   = sess["session_id"]
            title = (sess.get("title") or "New Chat")[:35]
            c1, c2 = st.columns([5, 1])
            if c1.button(title, key=f"sess_{sid}", use_container_width=True):
                st.session_state.session_id = sid
                st.session_state.history_cache = get_chat_history(sid, user_id)
                st.session_state.sql_history = []
                st.session_state.indexed_files = set()
                st.rerun()
            if c2.button("🗑", key=f"del_{sid}"):
                delete_session(sid, user_id)
                if st.session_state.session_id == sid:
                    st.session_state.session_id = create_session(user_id)
                    st.session_state.history_cache = []
                st.rerun()

    # ── MAIN AREA ──────────────────────────────────────────────
    mode_emoji = {"Chat": "💬", "QnA": "📄", "NL2SQL": "🗃️"}
    mode_label = {"Chat": "Chat", "QnA": "Document QnA", "NL2SQL": "SQL Query"}
    st.markdown(f"## {mode_emoji[mode]} {mode_label[mode]}")

    # Load history once
    if not st.session_state.history_cache:
        st.session_state.history_cache = get_chat_history(session_id, user_id)

    # Render history
    if mode != "NL2SQL":
        for msg in st.session_state.history_cache:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    else:
        for i, res in enumerate(st.session_state.sql_history):
            _render_sql_result(res, i)

    # ── Voice input ────────────────────────────────────────────
    voice_text = _voice_input(f"{mode}_{session_id}")

    # ── Text input ─────────────────────────────────────────────
    query = st.chat_input("Ask anything…") or voice_text

    if query:
        # Auto-title session on first message
        if len(st.session_state.history_cache) == 0:
            update_session_title(session_id, user_id, query[:50])

        # ── CHAT mode ─────────────────────────────────────────
        if mode == "Chat":
            save_message(session_id, user_id, "user", query)
            st.session_state.history_cache.append({"role": "user", "content": query})

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    messages = [
                        {"role": "system", "content": (
                            "You are a helpful, precise, and honest AI assistant. "
                            "Never hallucinate. If you don't know, say so clearly."
                        )},
                        *st.session_state.history_cache[-10:],  # last 10 messages only
                    ]
                    response = generate_chat_response(messages)
                st.markdown(response)

            save_message(session_id, user_id, "assistant", response)
            st.session_state.history_cache.append({"role": "assistant", "content": response})

        # ── QnA mode ──────────────────────────────────────────
        elif mode == "QnA":
            save_message(session_id, user_id, "user", query)
            st.session_state.history_cache.append({"role": "user", "content": query})

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                namespace = f"{user_id}_{session_id}"
                store = get_vector_store(namespace)

                if store["index"].ntotal == 0 and not st.session_state.indexed_files:
                    response = "⚠️ Please upload a document first using the sidebar."
                    st.markdown(response)
                else:
                    with st.spinner("Searching documents…"):
                        result = answer_from_documents(query, session_id, user_id)
                    response = result.get("answer", "Could not find an answer.")
                    st.markdown(response)
                    _confidence_bar(result.get("confidence", 0.5))

                    srcs = result.get("sources", [])
                    if srcs:
                        st.markdown(
                            "**Sources:** " + " ".join(
                                f'<span class="source-chip">{s}</span>' for s in srcs
                            ),
                            unsafe_allow_html=True,
                        )

            save_message(session_id, user_id, "assistant", response)
            st.session_state.history_cache.append({"role": "assistant", "content": response})

        # ── NL2SQL mode ────────────────────────────────────────
        elif mode == "NL2SQL":
            with st.spinner("Generating SQL and querying data…"):
                result = run_nl2sql_pipeline(query, session_id, user_id)
            result["question"] = query
            st.session_state.sql_history.append(result)

            save_message(session_id, user_id, "user", query)
            answer_text = result.get("error") or result.get("answer", "")
            save_message(
                session_id, user_id, "assistant",
                f"SQL: {result.get('sql', '')}\n\n{answer_text}",
            )
            st.rerun()

    # ── Summarize button — ALL modes ───────────────────────────
    st.divider()
    col_sum, col_clear = st.columns([3, 1])

    has_content = (
        st.session_state.history_cache or
        st.session_state.sql_history or
        st.session_state.indexed_files
    )

    if has_content:
        with col_sum:
            btn_label = {
                "Chat":   "📝 Summarize Chat",
                "QnA":    "📝 Summarize Documents",
                "NL2SQL": "📊 Summarize Data",
            }[mode]
            if st.button(btn_label, use_container_width=True):
                _summarize_session(session_id, user_id, mode)

# ═══════════════════════════════════════════════════════════════
# ROUTER
# ═══════════════════════════════════════════════════════════════

page = st.session_state.page

if page == "login":
    login_page()
elif page == "register":
    register_page()
else:
    chat_page()