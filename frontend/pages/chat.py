"""
chat.py — Frontend: calls FastAPI backend.

Key improvements:
- Multi-file upload per session (QnA + NL2SQL)
- Files from previous sessions are auto-restored when switching chats
- NL2SQL: "Generate Graph" button alongside each query result
- Graphs displayed inline (bar/line/pie saved as PNG per user/session)
- Cross-document answers show sources clearly
- Proper memory: standalone questions stored and injected every turn
"""

import sys
import os
import json
import requests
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

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

ACCEPTED_TYPES = [
    "pdf", "csv", "txt", "md", "docx", "doc",
    "pptx", "ppt", "odt",
    "xlsx", "xls",
    "db", "sqlite",
    "png", "jpg", "jpeg", "webp", "bmp", "tiff", "gif",
    "msg", "eml", "chm", "json", "xml",
]

NL2SQL_TYPES = ["csv", "xlsx", "xls", "db", "sqlite", "sql"]

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.confidence-bar { height:6px; border-radius:3px; background:#e0e0e0; margin-top:4px; }
.confidence-fill { height:100%; border-radius:3px; }
.source-chip {
    display:inline-block; background:#f0f4ff; border:1px solid #c7d2fe;
    border-radius:12px; padding:2px 10px; font-size:12px; margin:2px; color:#4338ca;
}
.sql-badge {
    background:#ecfdf5; border:1px solid #6ee7b7; border-radius:8px;
    padding:2px 8px; font-size:11px; color:#065f46; margin-left:6px;
}
.standalone-box {
    background: #f8f9ff; border-left: 3px solid #6366f1; border-radius: 6px;
    padding: 10px 14px; margin-top: 8px; font-size: 13px; color: #374151;
}
.summary-box {
    background: #f0fdf4; border-left: 3px solid #22c55e; border-radius: 6px;
    padding: 10px 14px; margin-top: 6px; font-size: 13px; color: #374151;
}
.file-badge {
    display:inline-block; background:#ede9fe; border:1px solid #a78bfa;
    border-radius:12px; padding:2px 10px; font-size:11px; margin:2px; color:#5b21b6;
}
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ─────────────────────────────────────────────────────
DEFAULTS = {
    "page": "login",
    "user_id": None,
    "token": None,
    "username": None,
    "session_id": None,
    "history_cache": [],
    "sql_history": [],
    "indexed_files": set(),
    "mode": "Chat",
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── API helpers ────────────────────────────────────────────────────────────────

def _headers():
    return {"Authorization": f"Bearer {st.session_state.token}"}

def _api(method: str, path: str, **kwargs):
    try:
        url = f"{API_BASE}{path}"
        r = getattr(requests, method)(url, headers=_headers(), timeout=90, **kwargs)
        if r.status_code == 401:
            st.session_state.clear()
            st.error("Session expired. Please login again.")
            st.rerun()
        return r
    except requests.ConnectionError:
        st.error(
            f"⚠️ Cannot connect to backend at {API_BASE}. "
            "Make sure the backend is running: `uvicorn backend.main:app --reload`"
        )
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# AUTH PAGES
# ═══════════════════════════════════════════════════════════════════════════════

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
                try:
                    r = requests.post(
                        f"{API_BASE}/auth/login",
                        json={"username": username, "password": password},
                        timeout=15,
                    )
                    if r.status_code == 200:
                        data = r.json()
                        st.session_state.token = data["token"]
                        st.session_state.user_id = data["user_id"]
                        st.session_state.username = username
                        r2 = requests.post(
                            f"{API_BASE}/sessions/new",
                            json={"title": "New Chat"},
                            headers={"Authorization": f"Bearer {data['token']}"},
                            timeout=15,
                        )
                        if r2.status_code == 200:
                            st.session_state.session_id = r2.json()["session_id"]
                        st.session_state.history_cache = []
                        st.session_state.sql_history = []
                        st.session_state.indexed_files = set()
                        st.session_state.page = "chat"
                        st.rerun()
                    else:
                        st.error(r.json().get("detail", "Login failed"))
                except requests.ConnectionError:
                    st.error(f"⚠️ Cannot connect to backend at {API_BASE}.")

        if c2.button("Register →", use_container_width=True):
            st.session_state.page = "register"
            st.rerun()


def register_page():
    col = st.columns([1, 2, 1])[1]
    with col:
        st.markdown("## 📝 Create Account")
        username = st.text_input("Username (min 3 chars)", key="reg_user")
        email = st.text_input("Email (optional)", key="reg_email")
        password = st.text_input("Password", type="password", key="reg_pass")
        st.caption("Min 8 chars · uppercase · lowercase · digit · special (@$!%*?&_#^)")
        c1, c2 = st.columns(2)
        if c1.button("Register", use_container_width=True):
            if not username or not password:
                st.error("Username and password are required.")
            else:
                try:
                    r = requests.post(
                        f"{API_BASE}/auth/register",
                        json={"username": username, "email": email or None, "password": password},
                        timeout=15,
                    )
                    if r.status_code == 200:
                        st.success("Account created! Please login.")
                        st.session_state.page = "login"
                        st.rerun()
                    else:
                        st.error(r.json().get("detail", "Registration failed"))
                except requests.ConnectionError:
                    st.error(f"⚠️ Cannot connect to backend at {API_BASE}.")
        if c2.button("← Back to Login", use_container_width=True):
            st.session_state.page = "login"
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _index_file(file_obj, mode: str) -> bool:
    """Upload and index a single file. Returns True on success."""
    fname = file_obj.name
    if fname in st.session_state.indexed_files:
        return False
    session_id = st.session_state.session_id
    endpoint = "/nl2sql/upload" if mode == "NL2SQL" else "/rag/upload"
    r = _api(
        "post", endpoint,
        data={"session_id": session_id},
        files={"file": (fname, file_obj.getvalue(), "application/octet-stream")},
    )
    if r and r.status_code == 200:
        st.session_state.indexed_files.add(fname)
        return True
    elif r:
        detail = r.json().get("detail", "Unknown error")
        st.warning(f"Upload failed for '{fname}': {detail}")
        return False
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


def _render_standalone_summary(standalone_question: str, answer_summary: str, key_suffix: str = ""):
    if not standalone_question and not answer_summary:
        return
    with st.expander("💡 Standalone Question & Answer Summary", expanded=False):
        if standalone_question:
            st.markdown(
                f'<div class="standalone-box">'
                f'<strong>🔍 Standalone Question:</strong><br>{standalone_question}'
                f'</div>',
                unsafe_allow_html=True,
            )
        if answer_summary:
            st.markdown(
                f'<div class="summary-box">'
                f'<strong>📝 Answer Summary:</strong><br>{answer_summary}'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_sql_result(res: dict, idx: int):
    """
    Render one NL2SQL result card.
    Includes 'Generate Graph' button if the result has numeric data.
    """
    question_preview = res.get("question", "")[:60]
    with st.expander(f"🗂️ Query {idx+1}: {question_preview}", expanded=(idx == len(st.session_state.sql_history) - 1)):
        sql = res.get("sql", "")
        rows = res.get("rows", [])
        cols = res.get("columns", [])
        summary = res.get("summary", "")
        answer = res.get("answer", "")
        error = res.get("error", "")
        n_tables = res.get("tables_loaded", 0)
        graph_path = res.get("graph_path")
        can_graph = res.get("can_graph", False)

        if n_tables:
            st.markdown(
                f"<span class='sql-badge'>📁 {n_tables} table(s) loaded</span>",
                unsafe_allow_html=True,
            )

        if error:
            st.error(error)
        else:
            if answer:
                st.markdown(f"**💬 Answer:** {answer}")

            if sql:
                st.code(sql, language="sql")

            if rows and cols:
                df = pd.DataFrame(rows, columns=cols)
                st.dataframe(df, use_container_width=True)

                if summary:
                    st.markdown("**📊 Insights:**")
                    st.markdown(summary)

                # ── Generate Graph button ──────────────────────────────────
                if can_graph:
                    btn_key = f"graph_btn_{idx}_{res.get('question', '')[:20]}"
                    if st.button("📈 Generate Graph", key=btn_key):
                        with st.spinner("Generating chart…"):
                            r = _api(
                                "post", "/nl2sql/generate-graph",
                                json={
                                    "session_id": st.session_state.session_id,
                                    "query": res.get("question", ""),
                                    "rows": rows,
                                    "columns": cols,
                                },
                            )
                            if r and r.status_code == 200:
                                data = r.json()
                                # Update the result's graph_path so it persists
                                st.session_state.sql_history[idx]["graph_path"] = data.get("graph_url")
                                st.session_state.sql_history[idx]["can_graph"] = False  # hide button
                                st.rerun()
                            elif r:
                                st.warning(r.json().get("detail", "Could not generate graph."))

            # Show graph if already generated
            if graph_path:
                _display_graph(graph_path, res.get("question", ""))

            if not rows and not error:
                st.info("No results returned for this query.")

    # Standalone rendered OUTSIDE the expander
    _render_standalone_summary(
        res.get("standalone_question", ""),
        res.get("answer_summary", ""),
        key_suffix=f"sql_{idx}",
    )


def _display_graph(graph_path: str, title: str = ""):
    """
    Display a graph — either from a URL (served by FastAPI) or a local path.
    """
    try:
        if graph_path.startswith("/graphs/"):
            # Served by FastAPI static files
            img_url = f"{API_BASE}{graph_path}"
            st.image(img_url, caption=title or "Query Result Chart", use_column_width=True)
        elif os.path.exists(graph_path):
            st.image(graph_path, caption=title or "Query Result Chart", use_column_width=True)
        else:
            st.warning("Graph file not found.")
    except Exception as e:
        st.warning(f"Could not display graph: {e}")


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
            r = _api("post", "/voice/transcribe",
                     files={"file": ("audio.wav", audio["bytes"], "audio/wav")})
            if r and r.status_code == 200:
                text = r.json().get("transcription", "")
                if text:
                    st.success(f"🎤 Heard: *{text}*")
                    return text
    except ImportError:
        pass
    except Exception as e:
        st.warning(f"Voice error: {e}")
    return ""


def _summarize_session(session_id, mode="Chat"):
    with st.spinner("Generating summary…"):
        r = _api("post", "/summarize", json={"session_id": session_id, "mode": mode})
        if r and r.status_code == 200:
            data = r.json()
            if data.get("topic"):
                st.markdown(f"**Topic:** {data['topic']}")
            st.markdown(data.get("summary", "No summary available."))
        elif r:
            st.error(r.json().get("detail", "Summary failed"))


def _restore_session_files(session_id: str):
    """
    When switching to a previous chat, fetch the list of files that were
    indexed in that session and restore st.session_state.indexed_files.
    """
    r = _api("get", f"/rag/files/{session_id}")
    if r and r.status_code == 200:
        data = r.json()
        st.session_state.indexed_files = set(data.get("files", []))
    else:
        st.session_state.indexed_files = set()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CHAT PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def chat_page():
    user_id = st.session_state.user_id
    if not user_id or not st.session_state.token:
        st.session_state.page = "login"
        st.rerun()

    if not st.session_state.session_id:
        r = _api("post", "/sessions/new", json={"title": "New Chat"})
        if r and r.status_code == 200:
            st.session_state.session_id = r.json()["session_id"]

    session_id = st.session_state.session_id

    # ── SIDEBAR ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"### 🧠 DocuMind.AI")
        st.caption(f"👤 {st.session_state.get('username', '')}")

        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()

        if st.button("➕ New Chat", use_container_width=True):
            r = _api("post", "/sessions/new", json={"title": "New Chat"})
            if r and r.status_code == 200:
                sid = r.json()["session_id"]
                st.session_state.session_id = sid
                st.session_state.history_cache = []
                st.session_state.sql_history = []
                st.session_state.indexed_files = set()
                st.rerun()

        st.divider()

        mode = st.radio(
            "Mode",
            ["Chat", "QnA", "NL2SQL"],
            index=["Chat", "QnA", "NL2SQL"].index(st.session_state.mode),
            key="mode_radio",
        )
        st.session_state.mode = mode

        # ── File upload section ───────────────────────────────────────────────
        if mode in ("QnA", "NL2SQL"):
            st.divider()
            st.markdown("**📁 Upload files**")

            if mode == "QnA":
                st.caption("Supports: PDF, DOCX, TXT, CSV, XLSX, PNG, JPG, JPEG, and more")
                file_types = ACCEPTED_TYPES
            else:
                st.caption("Supports: CSV, XLSX, XLS, DB, SQLite")
                file_types = NL2SQL_TYPES

            # Multi-file uploader
            uploads = st.file_uploader(
                "Upload one or more files",
                accept_multiple_files=True,
                type=file_types,
                key=f"uploader_{session_id}_{mode}",
            )

            if uploads:
                new_files = [f for f in uploads if f.name not in st.session_state.indexed_files]
                if new_files:
                    progress = st.progress(0)
                    for i, f in enumerate(new_files):
                        with st.spinner(f"Uploading {f.name}…"):
                            _index_file(f, mode)
                        progress.progress((i + 1) / len(new_files))
                    progress.empty()

            # Show indexed files for this session
            if st.session_state.indexed_files:
                st.markdown("**✅ Files in this session:**")
                for fn in sorted(st.session_state.indexed_files):
                    ext = fn.rsplit(".", 1)[-1].lower() if "." in fn else ""
                    icon = "🖼️" if ext in ("jpg", "jpeg", "png", "webp", "gif", "bmp") else \
                           "📊" if ext in ("csv", "xlsx", "xls") else \
                           "📄" if ext == "pdf" else "📁"
                    st.markdown(
                        f'<span class="file-badge">{icon} {fn}</span>',
                        unsafe_allow_html=True,
                    )

        st.divider()

        # ── Session list ──────────────────────────────────────────────────────
        st.markdown("**💬 Previous chats**")
        r = _api("get", "/sessions")
        sessions = r.json().get("sessions", []) if r and r.status_code == 200 else []

        for sess in sessions:
            sid = sess["session_id"]
            title = (sess.get("title") or "New Chat")[:35]
            is_active = sid == session_id
            label = f"▶ {title}" if is_active else title

            c1, c2 = st.columns([5, 1])
            if c1.button(label, key=f"sess_{sid}", use_container_width=True):
                st.session_state.session_id = sid
                # Load history
                r = _api("get", f"/sessions/{sid}/history")
                st.session_state.history_cache = (
                    r.json().get("history", []) if r and r.status_code == 200 else []
                )
                st.session_state.sql_history = []
                # Restore indexed files from this session
                _restore_session_files(sid)
                st.rerun()

            if c2.button("🗑", key=f"del_{sid}"):
                _api("delete", f"/sessions/{sid}")
                if st.session_state.session_id == sid:
                    r = _api("post", "/sessions/new", json={"title": "New Chat"})
                    if r and r.status_code == 200:
                        new_sid = r.json()["session_id"]
                        st.session_state.session_id = new_sid
                        st.session_state.history_cache = []
                        st.session_state.sql_history = []
                        st.session_state.indexed_files = set()
                st.rerun()

    # ── MAIN AREA ──────────────────────────────────────────────────────────────
    mode_emoji = {"Chat": "💬", "QnA": "📄", "NL2SQL": "🗃️"}
    mode_label = {"Chat": "Chat", "QnA": "Document QnA", "NL2SQL": "SQL Query"}
    st.markdown(f"## {mode_emoji[mode]} {mode_label[mode]}")

    # Show which files are loaded (QnA mode hint)
    if mode == "QnA" and st.session_state.indexed_files:
        files_str = ", ".join(sorted(st.session_state.indexed_files))
        st.caption(f"📚 Active documents: {files_str}")
        st.caption("💡 Tip: To query a specific file, include its name in your question (e.g. *'from report.pdf, what is...'*)")

    # Load history if empty
    if not st.session_state.history_cache:
        r = _api("get", f"/sessions/{session_id}/history")
        st.session_state.history_cache = (
            r.json().get("history", []) if r and r.status_code == 200 else []
        )

    # ── Render chat history ────────────────────────────────────────────────────
    if mode != "NL2SQL":
        for msg in st.session_state.history_cache:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    else:
        for i, res in enumerate(st.session_state.sql_history):
            _render_sql_result(res, i)

    # ── Voice input ────────────────────────────────────────────────────────────
    voice_text = _voice_input(f"{mode}_{session_id}")

    # ── Text input ─────────────────────────────────────────────────────────────
    query = st.chat_input("Ask anything…") or voice_text

    if query:

        # ── CHAT mode ──────────────────────────────────────────────────────────
        if mode == "Chat":
            st.session_state.history_cache.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    r = _api("post", "/chat", json={"session_id": session_id, "query": query})
                if r and r.status_code == 200:
                    data = r.json()
                    response = data["response"]
                    sq = data.get("standalone_question", "")
                    ans_sum = data.get("answer_summary", "")
                else:
                    response = "⚠️ Error contacting backend."
                    sq, ans_sum = "", ""
                st.markdown(response)
            _render_standalone_summary(sq, ans_sum, key_suffix=f"chat_{len(st.session_state.history_cache)}")
            st.session_state.history_cache.append({"role": "assistant", "content": response})

        # ── QnA mode ───────────────────────────────────────────────────────────
        elif mode == "QnA":
            st.session_state.history_cache.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
            sq, ans_sum = "", ""
            with st.chat_message("assistant"):
                if not st.session_state.indexed_files:
                    response = "⚠️ Please upload a document first using the sidebar."
                    st.markdown(response)
                else:
                    with st.spinner("Searching documents…"):
                        r = _api("post", "/rag/query", json={"session_id": session_id, "query": query})
                    if r and r.status_code == 200:
                        data = r.json()
                        response = data["answer"]
                        sq = data.get("standalone_question", "")
                        ans_sum = data.get("answer_summary", "")
                        st.markdown(response)
                        _confidence_bar(data.get("confidence", 0.5))
                        srcs = data.get("sources", [])
                        if srcs:
                            st.markdown(
                                "**Sources:** " + " ".join(
                                    f'<span class="source-chip">📄 {s}</span>' for s in srcs
                                ),
                                unsafe_allow_html=True,
                            )
                    else:
                        response = f"⚠️ {r.json().get('detail', 'Error') if r else 'Backend error'}"
                        st.markdown(response)
            _render_standalone_summary(sq, ans_sum, key_suffix=f"qna_{len(st.session_state.history_cache)}")
            st.session_state.history_cache.append({"role": "assistant", "content": response})

        # ── NL2SQL mode ────────────────────────────────────────────────────────
        elif mode == "NL2SQL":
            if not st.session_state.indexed_files:
                st.warning("⚠️ Please upload a CSV or Excel file first.")
            else:
                with st.spinner("Generating SQL and querying data…"):
                    r = _api(
                        "post", "/nl2sql/query",
                        json={
                            "session_id": session_id,
                            "query": query,
                            "generate_graph": False,  # User must click button to generate graph
                        },
                    )
                if r and r.status_code == 200:
                    result = r.json()
                    result["question"] = query
                    st.session_state.sql_history.append(result)
                else:
                    error_msg = r.json().get("detail", "Error") if r else "Backend error"
                    st.session_state.sql_history.append({
                        "question": query,
                        "error": error_msg,
                        "answer": "", "sql": "", "rows": [], "columns": [],
                        "standalone_question": "", "answer_summary": "",
                        "can_graph": False,
                    })
                st.rerun()

    # ── Summarize button ───────────────────────────────────────────────────────
    st.divider()
    has_content = (
        st.session_state.history_cache or
        st.session_state.sql_history or
        st.session_state.indexed_files
    )
    if has_content:
        btn_label = {
            "Chat": "📝 Summarize Chat",
            "QnA": "📝 Summarize Documents",
            "NL2SQL": "📊 Summarize Data",
        }[mode]
        col_sum, _ = st.columns([3, 1])
        with col_sum:
            if st.button(btn_label, use_container_width=True):
                _summarize_session(session_id, mode)


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ═══════════════════════════════════════════════════════════════════════════════

page = st.session_state.page
if page == "login": 
    login_page()
elif page == "register":
    register_page()
else:
    chat_page()