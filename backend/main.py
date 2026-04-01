# backend/main.py
"""
main.py — FastAPI Backend for DocuMind.AI
All endpoints testable via Swagger at http://localhost:8000/docs
"""

import os
import sys
import uuid
import tempfile
import json
from typing import Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── path setup ────────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database.db_manager import init_all_dbs, validate_user
from auth.auth_handler import register_user, login_user
from auth.jwt_handler import decode_token
from auth.password_utils import validate_password
from backend.core.chat_history_manager import (
    create_session, get_sessions, get_chat_history,
    save_message, delete_session, update_session_title,
    save_file_memory, get_file_memory, save_summary,
)
from backend.llm.groq_client import generate_chat_response
from backend.sql.nl2sql import run_nl2sql_pipeline, generate_sql_summary_all
from backend.rag.rag_pipeline import (
    process_document,
    answer_from_documents,
    summarize_documents,
    generate_standalone_and_summary,
)
from backend.rag.vector_store import get_vector_store
from backend.core.document_loader import load_document_from_bytes
from backend.core.voice_handler import transcribe_groq

# ── init DB ───────────────────────────────────────────────────
init_all_dbs()

# ── app ───────────────────────────────────────────────────────
app = FastAPI(
    title="DocuMind.AI API",
    description="Backend API for DocuMind.AI — Chat, RAG, NL2SQL, Voice",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════
# SCHEMAS
# ═══════════════════════════════════════════════════════════════

class RegisterRequest(BaseModel):
    username: str
    password: str
    email: Optional[str] = None

class LoginRequest(BaseModel):
    username: str
    password: str

class ChatRequest(BaseModel):
    session_id: str
    query: str

class NewSessionRequest(BaseModel):
    title: Optional[str] = "New Chat"

class DeleteSessionRequest(BaseModel):
    session_id: str

class NL2SQLRequest(BaseModel):
    session_id: str
    query: str

class RAGQueryRequest(BaseModel):
    session_id: str
    query: str

class SummarizeRequest(BaseModel):
    session_id: str
    mode: Optional[str] = "Chat"  # Chat | QnA | NL2SQL

class StandaloneRequest(BaseModel):
    session_id: str
    question: str
    answer: str

# ═══════════════════════════════════════════════════════════════
# AUTH DEPENDENCY
# ═══════════════════════════════════════════════════════════════

def get_current_user(authorization: Optional[str] = Header(None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid token")
    token = authorization.split(" ", 1)[1]
    payload = decode_token(token)
    if not payload or "user_id" not in payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload["user_id"]

# ═══════════════════════════════════════════════════════════════
# AUTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.post("/auth/register", tags=["Auth"], summary="Register a new user")
def register(req: RegisterRequest):
    """Register a new user. Password must be min 8 chars, 1 uppercase, 1 lowercase, 1 digit, 1 special char."""
    result = register_user(req.username, req.email, req.password)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result

@app.post("/auth/login", tags=["Auth"], summary="Login and get JWT token")
def login(req: LoginRequest):
    """Login with username and password. Returns JWT token and user_id."""
    result = login_user(req.username, req.password)
    if "error" in result:
        raise HTTPException(status_code=401, detail=result["error"])
    return result

# ═══════════════════════════════════════════════════════════════
# SESSION ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.post("/sessions/new", tags=["Sessions"], summary="Create a new chat session")
def new_session(req: NewSessionRequest, user_id: str = Depends(get_current_user)):
    session_id = create_session(user_id, req.title)
    return {"session_id": session_id, "title": req.title}

@app.get("/sessions", tags=["Sessions"], summary="List all sessions for the current user")
def list_sessions(user_id: str = Depends(get_current_user)):
    sessions = get_sessions(user_id)
    return {"sessions": sessions}

@app.delete("/sessions/{session_id}", tags=["Sessions"], summary="Delete a chat session")
def remove_session(session_id: str, user_id: str = Depends(get_current_user)):
    delete_session(session_id, user_id)
    try:
        from backend.rag.vector_store import delete_vector_store
        delete_vector_store(f"{user_id}_{session_id}")
    except Exception:
        pass
    return {"message": "Session deleted"}

@app.get("/sessions/{session_id}/history", tags=["Sessions"], summary="Get chat history for a session")
def get_history(session_id: str, user_id: str = Depends(get_current_user)):
    history = get_chat_history(session_id, user_id)
    return {"history": history}

# ═══════════════════════════════════════════════════════════════
# CHAT ENDPOINT
# ═══════════════════════════════════════════════════════════════

@app.post("/chat", tags=["Chat"], summary="General chat (no document context)")
def chat(req: ChatRequest, user_id: str = Depends(get_current_user)):
    """General AI chat with full session memory."""
    session_id = req.session_id
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    history = get_chat_history(session_id, user_id)

    if len(history) == 0:
        update_session_title(session_id, user_id, query[:50])

    save_message(session_id, user_id, "user", query)
    history.append({"role": "user", "content": query})

    messages = [
        {"role": "system", "content": (
            "You are a helpful, precise, and honest AI assistant. "
            "Never hallucinate. If you don't know, say so clearly."
        )},
        *history[-20:],
    ]

    response = generate_chat_response(messages)
    if not response:
        raise HTTPException(status_code=500, detail="LLM failed to generate response")

    save_message(session_id, user_id, "assistant", response)

    # Auto generate standalone question + answer summary
    standalone_data = generate_standalone_and_summary(
    query, response, session_id, user_id, mode="CHAT"
)

    return {
        "response": response,
        "session_id": session_id,
        "standalone_question": standalone_data.get("standalone_question", ""),
        "answer_summary": standalone_data.get("answer_summary", ""),
    }

# ═══════════════════════════════════════════════════════════════
# RAG / DOCUMENT UPLOAD & QnA ENDPOINTS
# ═══════════════════════════════════════════════════════════════

ACCEPTED_EXTENSIONS = {
    "pdf", "csv", "txt", "md", "docx", "doc",
    "pptx", "ppt", "odt", "xlsx", "xls",
    "db", "sqlite", "png", "jpg", "jpeg", "webp",
    "msg", "eml", "chm",
}

@app.post("/rag/upload", tags=["RAG"], summary="Upload and index a document for RAG QnA")
async def upload_document(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
):
    """Upload a document. It will be chunked, embedded, and stored in the vector DB."""
    filename = file.filename or "upload"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ACCEPTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Supported: {', '.join(sorted(ACCEPTED_EXTENSIONS))}"
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    save_file_memory(session_id, user_id, filename, file_bytes)

    doc = load_document_from_bytes(file_bytes, filename, user_id, session_id)
    text = doc.get("text", "")
    imgs = doc.get("image_bytes", [])
    doc_type = doc.get("type", "text")

    if not text and not imgs:
        raise HTTPException(status_code=422, detail=f"Could not extract content from {filename}")

    success = process_document(text, user_id, session_id, image_bytes_list=imgs, source_name=filename)

    return {
        "message": f"Successfully indexed {filename}",
        "filename": filename,
        "doc_type": doc_type,
        "chars_extracted": len(text),
        "images_found": len(imgs),
        "indexed": success,
        "session_id": session_id,
    }

@app.post("/rag/query", tags=["RAG"], summary="Ask a question about uploaded documents")
def rag_query(req: RAGQueryRequest, user_id: str = Depends(get_current_user)):
    """Query indexed documents using RAG. Maintains full chat memory for follow-ups."""
    session_id = req.session_id
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    namespace = f"{user_id}_{session_id}"
    store = get_vector_store(namespace)
    if store["index"].ntotal == 0:
        raise HTTPException(status_code=422, detail="No documents indexed yet. Please upload a file first.")

    history = get_chat_history(session_id, user_id)
    if len(history) == 0:
        update_session_title(session_id, user_id, query[:50])

    save_message(session_id, user_id, "user", query)

    result = answer_from_documents(query, session_id, user_id)
    response = result.get("answer", "Could not find an answer.")

    save_message(session_id, user_id, "assistant", response)

    # Auto generate standalone question + answer summary
    standalone_data = generate_standalone_and_summary(
        query, response, session_id, user_id, mode="QNA"
    )

    return {
        "answer": response,
        "confidence": result.get("confidence", 0.0),
        "sources": result.get("sources", []),
        "session_id": session_id,
        "standalone_question": standalone_data.get("standalone_question", ""),
        "answer_summary": standalone_data.get("answer_summary", ""),
    }

@app.post("/rag/summarize", tags=["RAG"], summary="Summarize uploaded documents")
def rag_summarize(req: SummarizeRequest, user_id: str = Depends(get_current_user)):
    summary = summarize_documents(req.session_id, user_id)
    return {"summary": summary}

@app.get("/rag/files/{session_id}", tags=["RAG"], summary="List files uploaded in a session")
def list_files(session_id: str, user_id: str = Depends(get_current_user)):
    files = get_file_memory(session_id, user_id)
    return {"files": [f["filename"] for f in files]}

# ═══════════════════════════════════════════════════════════════
# NL2SQL ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.post("/nl2sql/upload", tags=["NL2SQL"], summary="Upload a structured file (CSV/XLSX/DB) for NL2SQL")
async def nl2sql_upload(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
):
    """Upload CSV, XLSX, XLS, DB, or SQL files for NL2SQL queries."""
    filename = file.filename or "upload"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    sql_exts = {"csv", "xlsx", "xls", "db", "sqlite", "sql"}
    if ext not in sql_exts:
        raise HTTPException(
            status_code=400,
            detail=f"NL2SQL supports: {', '.join(sorted(sql_exts))}. Got: .{ext}"
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    save_file_memory(session_id, user_id, filename, file_bytes)

    from backend.sql.nl2sql import create_temp_db
    files = get_file_memory(session_id, user_id)
    _, tables_info = create_temp_db(files)

    return {
        "message": f"File '{filename}' uploaded and ready for SQL queries",
        "filename": filename,
        "tables_detected": tables_info,
        "session_id": session_id,
    }

@app.post("/nl2sql/query", tags=["NL2SQL"], summary="Run NL2SQL query with full chat memory")
def nl2sql_query(req: NL2SQLRequest, user_id: str = Depends(get_current_user)):
    """Ask a natural language question over uploaded structured data."""
    session_id = req.session_id
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    files = get_file_memory(session_id, user_id)
    if not files:
        raise HTTPException(status_code=422, detail="No files uploaded. Please upload a CSV or Excel file first.")

    history = get_chat_history(session_id, user_id)
    if len(history) == 0:
        update_session_title(session_id, user_id, query[:50])

    save_message(session_id, user_id, "user", query)

    result = run_nl2sql_pipeline(query, session_id, user_id, chat_history=history)
    answer = result.get("error") or result.get("answer", "")

    save_message(
        session_id, user_id, "assistant",
        f"SQL: {result.get('sql', '')}\n\n{answer}"
    )

    # Auto generate standalone question + answer summary
    standalone_data = generate_standalone_and_summary(
    query, answer, session_id, user_id, mode="NL2SQL"
)
    return {
        "answer": answer,
        "sql": result.get("sql", ""),
        "rows": result.get("rows", []),
        "columns": result.get("columns", []),
        "summary": result.get("summary", ""),
        "tables_loaded": result.get("tables_loaded", 0),
        "session_id": session_id,
        "standalone_question": standalone_data.get("standalone_question", ""),
        "answer_summary": standalone_data.get("answer_summary", ""),
    }

@app.post("/nl2sql/summarize", tags=["NL2SQL"], summary="Summarize all data in a NL2SQL session")
def nl2sql_summarize(req: SummarizeRequest, user_id: str = Depends(get_current_user)):
    summary = generate_sql_summary_all(req.session_id, user_id)
    return {"summary": summary}

# ═══════════════════════════════════════════════════════════════
# VOICE ENDPOINT
# ═══════════════════════════════════════════════════════════════

@app.post("/voice/transcribe", tags=["Voice"], summary="Transcribe audio to text using Groq Whisper")
async def transcribe_voice(
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
):
    """Upload an audio file (WAV, MP3, M4A, OGG, FLAC) and get back transcribed text."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty")
    filename = file.filename or "audio.wav"
    text = transcribe_groq(audio_bytes, filename=filename)
    if not text:
        raise HTTPException(status_code=422, detail="Could not transcribe audio")
    return {"transcription": text, "filename": filename}

# ═══════════════════════════════════════════════════════════════
# STANDALONE QUESTION ENDPOINT (called by frontend after each answer)
# ═══════════════════════════════════════════════════════════════

@app.post("/standalone", tags=["Chat"], summary="Generate standalone question + answer summary")
def standalone(req: StandaloneRequest, user_id: str = Depends(get_current_user)):
    """Generate a standalone question and concise answer summary for any Q&A turn."""
    result = generate_standalone_and_summary(
    req.question, req.answer, req.session_id, user_id, mode="CHAT"
)
    return result

# ═══════════════════════════════════════════════════════════════
# SUMMARIZE ENDPOINT (all modes)
# ═══════════════════════════════════════════════════════════════

@app.post("/summarize", tags=["Chat"], summary="Summarize chat, documents, or data")
def summarize(req: SummarizeRequest, user_id: str = Depends(get_current_user)):
    """
    Summarize based on mode:
    - Chat: summarizes conversation history
    - QnA: summarizes indexed documents
    - NL2SQL: summarizes structured data
    """
    session_id = req.session_id
    mode = req.mode or "Chat"

    if mode == "NL2SQL":
        summary = generate_sql_summary_all(session_id, user_id)
        return {"summary": summary, "mode": mode}

    if mode == "QnA":
        summary = summarize_documents(session_id, user_id)
        return {"summary": summary, "mode": mode}

    # Chat mode
    history = get_chat_history(session_id, user_id)
    if not history:
        return {"summary": "No chat history to summarize.", "mode": mode}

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
        save_summary(session_id, user_id, q, s)

    return {"summary": s, "topic": q, "mode": mode}

