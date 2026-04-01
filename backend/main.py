"""
main.py — FastAPI Backend for DocuMind.AI

Changes from original:
- /rag/upload and /nl2sql/upload now support multiple files per session
- /nl2sql/query accepts optional generate_graph=true param
- /nl2sql/graph endpoint to explicitly request a graph for a result
- /rag/files/{session_id} returns files with metadata for session restore
- JPEG/JPG and all image types now properly handled (document_loader fix)
- Vector store auto-loaded from disk when switching to previous sessions
"""

import os
import sys
import uuid
import tempfile
import json
from typing import Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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
from backend.sql.nl2sql import run_nl2sql_pipeline, generate_sql_summary_all, generate_graph
from backend.rag.rag_pipeline import (
    process_document,
    answer_from_documents,
    summarize_documents,
    generate_standalone_and_summary,
)
from backend.rag.vector_store import get_vector_store, list_sources, delete_vector_store
from backend.core.document_loader import load_document_from_bytes
from backend.core.voice_handler import transcribe_groq

init_all_dbs()

app = FastAPI(
    title="DocuMind.AI API",
    description="Backend API for DocuMind.AI — Chat, RAG, NL2SQL, Voice, Graphs",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve graphs as static files
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_graphs_dir = os.path.join(_project_root, "graphs")
os.makedirs(_graphs_dir, exist_ok=True)
app.mount("/graphs", StaticFiles(directory=_graphs_dir), name="graphs")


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
    generate_graph: Optional[bool] = False  # NEW: request graph generation

class GraphRequest(BaseModel):
    session_id: str
    query: str
    rows: list
    columns: list

class RAGQueryRequest(BaseModel):
    session_id: str
    query: str

class SummarizeRequest(BaseModel):
    session_id: str
    mode: Optional[str] = "Chat"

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

@app.post("/auth/register", tags=["Auth"])
def register(req: RegisterRequest):
    result = register_user(req.username, req.email, req.password)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result

@app.post("/auth/login", tags=["Auth"])
def login(req: LoginRequest):
    result = login_user(req.username, req.password)
    if "error" in result:
        raise HTTPException(status_code=401, detail=result["error"])
    return result


# ═══════════════════════════════════════════════════════════════
# SESSION ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.post("/sessions/new", tags=["Sessions"])
def new_session(req: NewSessionRequest, user_id: str = Depends(get_current_user)):
    session_id = create_session(user_id, req.title)
    return {"session_id": session_id, "title": req.title}

@app.get("/sessions", tags=["Sessions"])
def list_sessions(user_id: str = Depends(get_current_user)):
    sessions = get_sessions(user_id)
    return {"sessions": sessions}

@app.delete("/sessions/{session_id}", tags=["Sessions"])
def remove_session(session_id: str, user_id: str = Depends(get_current_user)):
    delete_session(session_id, user_id)
    try:
        delete_vector_store(f"{user_id}_{session_id}")
    except Exception:
        pass
    return {"message": "Session deleted"}

@app.get("/sessions/{session_id}/history", tags=["Sessions"])
def get_history(session_id: str, user_id: str = Depends(get_current_user)):
    history = get_chat_history(session_id, user_id)
    return {"history": history}


# ═══════════════════════════════════════════════════════════════
# CHAT ENDPOINT
# ═══════════════════════════════════════════════════════════════

@app.post("/chat", tags=["Chat"])
def chat(req: ChatRequest, user_id: str = Depends(get_current_user)):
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
    standalone_data = generate_standalone_and_summary(query, response, session_id, user_id, mode="CHAT")

    return {
        "response": response,
        "session_id": session_id,
        "standalone_question": standalone_data.get("standalone_question", ""),
        "answer_summary": standalone_data.get("answer_summary", ""),
    }


# ═══════════════════════════════════════════════════════════════
# RAG / DOCUMENT UPLOAD & QnA ENDPOINTS
# ═══════════════════════════════════════════════════════════════

# Extended accepted types — all image formats now supported including JPEG/JPG
ACCEPTED_EXTENSIONS = {
    "pdf", "csv", "txt", "md", "docx", "doc",
    "pptx", "ppt", "odt", "xlsx", "xls",
    "db", "sqlite", "png", "jpg", "jpeg", "webp", "bmp", "tiff", "gif",
    "msg", "eml", "chm", "json", "xml", "rtf", "sql",
}


@app.post("/rag/upload", tags=["RAG"],
          summary="Upload one or more documents for RAG QnA")
async def upload_document(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
):
    """
    Upload a document. Chunked, embedded, stored in vector DB under
    namespace = user_id_session_id. Multiple uploads in same session
    are additive — all files remain searchable together.
    """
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

    # Persist file bytes for session restore
    save_file_memory(session_id, user_id, filename, file_bytes)

    # Load document (JPEG/JPG/PNG etc. now correctly routed to OCR handler)
    doc = load_document_from_bytes(file_bytes, filename, user_id, session_id)
    text = doc.get("text", "")
    imgs = doc.get("image_bytes", [])
    doc_type = doc.get("type", "text")

    if not text and not imgs:
        raise HTTPException(
            status_code=422,
            detail=f"Could not extract any content from '{filename}'. "
                   f"The file may be empty, corrupted, or password-protected."
        )

    # Index in vector store (namespace = user_id_session_id)
    success = process_document(text, user_id, session_id,
                               image_bytes_list=imgs, source_name=filename)

    return {
        "message": f"Successfully indexed '{filename}'",
        "filename": filename,
        "doc_type": doc_type,
        "chars_extracted": len(text),
        "images_found": len(imgs),
        "indexed": success,
        "session_id": session_id,
    }


@app.post("/rag/query", tags=["RAG"],
          summary="Ask a question about uploaded documents")
def rag_query(req: RAGQueryRequest, user_id: str = Depends(get_current_user)):
    """
    Query indexed documents using RAG.
    - If user says "from <filename>", only that file is searched.
    - If multiple files match, answers cite all sources.
    - Full chat memory for follow-up questions.
    - Previous session files are auto-loaded from disk.
    """
    session_id = req.session_id
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    namespace = f"{user_id}_{session_id}"
    store = get_vector_store(namespace)

    if store["index"].ntotal == 0:
        raise HTTPException(
            status_code=422,
            detail="No documents indexed yet. Please upload a file first."
        )

    history = get_chat_history(session_id, user_id)
    if len(history) == 0:
        update_session_title(session_id, user_id, query[:50])

    save_message(session_id, user_id, "user", query)

    result = answer_from_documents(query, session_id, user_id)
    response = result.get("answer", "Could not find an answer.")

    save_message(session_id, user_id, "assistant", response)

    standalone_data = generate_standalone_and_summary(query, response, session_id, user_id, mode="QNA")

    # Include indexed sources for UI display
    sources_in_session = list_sources(namespace)

    return {
        "answer": response,
        "confidence": result.get("confidence", 0.0),
        "sources": result.get("sources", []),
        "all_sources": sources_in_session,
        "session_id": session_id,
        "standalone_question": standalone_data.get("standalone_question", ""),
        "answer_summary": standalone_data.get("answer_summary", ""),
    }


@app.post("/rag/summarize", tags=["RAG"])
def rag_summarize(req: SummarizeRequest, user_id: str = Depends(get_current_user)):
    summary = summarize_documents(req.session_id, user_id)
    return {"summary": summary}


@app.get("/rag/files/{session_id}", tags=["RAG"],
         summary="List files uploaded in a session")
def list_files(session_id: str, user_id: str = Depends(get_current_user)):
    """
    Returns files indexed in this session.
    Used by frontend to restore file list when switching to a previous chat.
    """
    files = get_file_memory(session_id, user_id)
    namespace = f"{user_id}_{session_id}"
    sources = list_sources(namespace)
    return {
        "files": [f["filename"] for f in files],
        "indexed_sources": sources,
        "count": len(files),
    }


# ═══════════════════════════════════════════════════════════════
# NL2SQL ENDPOINTS
# ═══════════════════════════════════════════════════════════════

NL2SQL_EXTENSIONS = {"csv", "xlsx", "xls", "db", "sqlite", "sql"}


@app.post("/nl2sql/upload", tags=["NL2SQL"],
          summary="Upload a structured file for NL2SQL")
async def nl2sql_upload(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
):
    filename = file.filename or "upload"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in NL2SQL_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"NL2SQL supports: {', '.join(sorted(NL2SQL_EXTENSIONS))}. Got: .{ext}"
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
        "tables_detected": [
            {
                "table": t.get("table"),
                "columns": t.get("columns"),
                "rows": t.get("rows"),
            }
            for t in tables_info
        ],
        "session_id": session_id,
    }


@app.post("/nl2sql/query", tags=["NL2SQL"],
          summary="Run NL2SQL query with full chat memory")
def nl2sql_query(req: NL2SQLRequest, user_id: str = Depends(get_current_user)):
    """
    Ask natural language questions over uploaded structured data.
    Set generate_graph=true to also produce a bar/line/pie chart.
    Complex queries (JOINs, AVG, aggregates) are now handled accurately.
    """
    session_id = req.session_id
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    files = get_file_memory(session_id, user_id)
    if not files:
        raise HTTPException(
            status_code=422,
            detail="No files uploaded. Please upload a CSV or Excel file first."
        )

    history = get_chat_history(session_id, user_id)
    if len(history) == 0:
        update_session_title(session_id, user_id, query[:50])

    save_message(session_id, user_id, "user", query)

    result = run_nl2sql_pipeline(
        query, session_id, user_id,
        chat_history=history,
        generate_graph_flag=req.generate_graph,
    )

    answer = result.get("error") or result.get("answer", "")
    save_message(
        session_id, user_id, "assistant",
        f"SQL: {result.get('sql', '')}\n\n{answer}"
    )

    standalone_data = generate_standalone_and_summary(query, answer, session_id, user_id, mode="NL2SQL")

    return {
        "answer": answer,
        "sql": result.get("sql", ""),
        "rows": result.get("rows", []),
        "columns": result.get("columns", []),
        "summary": result.get("summary", ""),
        "tables_loaded": result.get("tables_loaded", 0),
        "session_id": session_id,
        "graph_path": result.get("graph_path"),
        "can_graph": result.get("can_graph", False),
        "standalone_question": standalone_data.get("standalone_question", ""),
        "answer_summary": standalone_data.get("answer_summary", ""),
    }


@app.post("/nl2sql/generate-graph", tags=["NL2SQL"],
          summary="Generate a graph from NL2SQL result data")
def nl2sql_generate_graph(req: GraphRequest, user_id: str = Depends(get_current_user)):
    """
    Generate a graph for a previously returned NL2SQL result.
    Pass the rows and columns from the /nl2sql/query response.
    """
    if not req.rows or not req.columns:
        raise HTTPException(status_code=400, detail="No data provided for graph generation")

    import hashlib
    query_id = hashlib.md5((req.query + req.session_id).encode()).hexdigest()[:10]

    graph_path = generate_graph(
        req.rows, req.columns, req.query,
        user_id, req.session_id, query_id
    )

    if not graph_path:
        raise HTTPException(
            status_code=422,
            detail="Cannot generate graph: data has no suitable numeric columns."
        )

    rel_path = os.path.relpath(graph_path, _project_root)
    return {
        "graph_path": rel_path,
        "graph_url": f"/graphs/{user_id}/{req.session_id}/{os.path.basename(graph_path)}",
    }


@app.post("/nl2sql/summarize", tags=["NL2SQL"])
def nl2sql_summarize(req: SummarizeRequest, user_id: str = Depends(get_current_user)):
    summary = generate_sql_summary_all(req.session_id, user_id)
    return {"summary": summary}


# ═══════════════════════════════════════════════════════════════
# VOICE ENDPOINT
# ═══════════════════════════════════════════════════════════════

@app.post("/voice/transcribe", tags=["Voice"])
async def transcribe_voice(
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
):
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty")
    filename = file.filename or "audio.wav"
    text = transcribe_groq(audio_bytes, filename=filename)
    if not text:
        raise HTTPException(status_code=422, detail="Could not transcribe audio")
    return {"transcription": text, "filename": filename}


# ═══════════════════════════════════════════════════════════════
# STANDALONE QUESTION ENDPOINT
# ═══════════════════════════════════════════════════════════════

@app.post("/standalone", tags=["Chat"])
def standalone(req: StandaloneRequest, user_id: str = Depends(get_current_user)):
    result = generate_standalone_and_summary(
        req.question, req.answer, req.session_id, user_id, mode="CHAT"
    )
    return result


# ═══════════════════════════════════════════════════════════════
# SUMMARIZE ENDPOINT (all modes)
# ═══════════════════════════════════════════════════════════════

@app.post("/summarize", tags=["Chat"])
def summarize(req: SummarizeRequest, user_id: str = Depends(get_current_user)):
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