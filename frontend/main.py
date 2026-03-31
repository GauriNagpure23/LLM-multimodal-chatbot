"""
main.py  —  Landing page: beautiful gradient UI with 2×2 feature grid
"""

import streamlit as st
from dotenv import load_dotenv

# ✅ MUST be first Streamlit command
st.set_page_config(
    page_title="DocuMind.AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

load_dotenv()

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>

/* ── 🔥 COMPLETE STREAMLIT RESET (FINAL FIX) ───────────────── */

/* Remove ALL default spacing */
html, body, .stApp {
    margin: 0 !important;
    padding: 0 !important;
}

/* Remove Streamlit main container spacing */
section.main > div:first-child {
    padding-top: 0rem !important;
    margin-top: 0rem !important;
}

/* 🔥 CRITICAL FIX (hidden wrapper) */
div[data-testid="stAppViewContainer"] {
    padding: 0 !important;
    margin: 0 !important;
}

/* Remove block container spacing */
.block-container {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100% !important;
}

/* Remove header completely */
header[data-testid="stHeader"] {
    display: none !important;
}

/* Remove sidebar/footer */
footer { display: none !important; }
[data-testid="stSidebar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }

/* ── 🔥 FULLSCREEN BACKGROUND FIX ───────────────── */

/* THIS FIXES THE BLANK SPACE ISSUE COMPLETELY */
.landing-bg {
    position: fixed;   /* KEY FIX */
    top: 0;
    left: 0;
    width: 100%;
    height: 100vh;

    background: linear-gradient(135deg,
        #05060f 0%,
        #0f172a 40%,
        #111827 70%,
        #020617 100%);

    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;

    padding: 40px 20px;
}

/* ── TITLE ───────────────── */
.main-title {
    font-size: 4.5rem;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(90deg, #818cf8, #f472b6, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

.main-subtitle {
    font-size: 1.3rem;
    color: rgba(255,255,255,0.65);
    text-align: center;
    margin-bottom: 60px;
}

/* ── GRID CENTER FIX ───────────────── */
.cards-wrapper {
    display: flex;
    justify-content: center;
    width: 100%;
}

.cards-grid {
    display: grid;
    grid-template-columns: repeat(2, 340px);
    gap: 28px;
}

/* ── CARDS ───────────────── */
.feature-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 18px;
    padding: 28px;
    backdrop-filter: blur(10px);
    transition: 0.3s;
}
.feature-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 12px 40px rgba(99,102,241,0.3);
}

.card-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: white;
    margin-top: 10px;
}

.card-desc {
    font-size: 1rem;
    color: rgba(255,255,255,0.6);
}

/* ── BADGES ───────────────── */
.badge-row {
    margin-top: 50px;
    display: flex;
    justify-content: center;
    gap: 14px;
}
.badge {
    background: rgba(255,255,255,0.08);
    padding: 8px 16px;
    border-radius: 20px;
    font-size: 0.85rem;
    color: rgba(255,255,255,0.75);
}

/* ── BUTTON ───────────────── */
div.stButton > button {
    margin-top: 40px;
    background: linear-gradient(135deg, #6366f1, #ec4899);
    color: white;
    border-radius: 50px;
    padding: 16px 60px;
    font-size: 1.2rem;
    font-weight: 700;
}

/* ── FOOTER ───────────────── */
.footer-tag {
    margin-top: 40px;
    font-size: 0.8rem;
    color: rgba(255,255,255,0.3);
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# ── UI ────────────────────────────────────────────────────────
st.markdown('<div class="landing-bg">', unsafe_allow_html=True)

st.markdown('<div class="main-title">🧠 DocuMind.AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="main-subtitle">Your intelligent multimodal assistant — Chat · Documents · SQL · Vision</div>',
    unsafe_allow_html=True,
)

# GRID
st.markdown("""
<div class="cards-wrapper">
<div class="cards-grid">

<div class="feature-card">
💬
<div class="card-title">Smart Chat</div>
<div class="card-desc">Conversational AI with memory.</div>
</div>

<div class="feature-card">
📄
<div class="card-title">Document QnA</div>
<div class="card-desc">Upload and query documents instantly.</div>
</div>

<div class="feature-card">
🗃️
<div class="card-title">NL → SQL</div>
<div class="card-desc">Ask questions over structured data.</div>
</div>

<div class="feature-card">
🖼️
<div class="card-title">Vision + Voice</div>
<div class="card-desc">Image + voice understanding.</div>
</div>

</div>
</div>
""", unsafe_allow_html=True)

# BADGES
st.markdown("""
<div class="badge-row">
<span class="badge">⚡ Groq</span>
<span class="badge">📊 FAISS</span>
<span class="badge">🎙️ Whisper</span>
</div>
""", unsafe_allow_html=True)

# BUTTON
col1, col2, col3 = st.columns([1,2,1])
with col2:
    if st.button("🚀 Get Started", use_container_width=True):
        st.switch_page("pages/chat.py")

st.markdown('<div class="footer-tag">Built with Streamlit · Groq · FAISS</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)