# backend/rag/rag_pipeline.py
"""
rag_pipeline.py — Core RAG functions used by main.py

Exports:
    process_document(text, user_id, session_id, image_bytes_list=None, source_name=None) -> bool
    answer_from_documents(query, session_id, user_id) -> dict
    summarize_documents(session_id, user_id) -> str
    generate_standalone_and_summary(user_question, assistant_answer, session_id, user_id, mode) -> dict
"""

import io
import json
from typing import List, Optional

from backend.rag.vector_store import add_documents, search_documents_with_metadata, get_vector_store
from backend.rag.embedder import embed_text, embed_image
from backend.core.chat_history_manager import get_chat_history, save_summary
from backend.llm.groq_client import generate_chat_response

# ── Import standalone manager ──────────────────────────────────────────────
from backend.core.standalone_manager import (
    generate_and_store_standalone,
    get_standalone_context,
)

import re


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    if not text:
        return []
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        last_period = chunk.rfind(".")
        if last_period != -1 and last_period > (chunk_size // 4):
            chunk = chunk[:last_period + 1]
        chunk = chunk.strip()
        if chunk and len(chunk) >= 40:
            chunks.append(chunk)
        start += (chunk_size - overlap)
    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# 1. PROCESS DOCUMENT — chunk + embed + store
# ──────────────────────────────────────────────────────────────────────────────

def process_document(
    text: str,
    user_id: str,
    session_id: str,
    image_bytes_list: Optional[List[bytes]] = None,
    source_name: str = "document",
) -> bool:
    """
    Chunk text (and optionally embed images) and add them to the vector store.
    Returns True if at least one chunk was indexed.
    """
    namespace = f"{user_id}_{session_id}"
    indexed = False

    # ── Text chunks ───────────────────────────────────────────────────────────
    if text and text.strip():
        chunks = _chunk_text(text)
        if chunks:
            metadatas = [
                {"source": source_name, "chunk_index": i, "type": "text"}
                for i in range(len(chunks))
            ]
            try:
                add_documents(namespace, chunks, metadatas)
                indexed = True
                print(f"✅ Indexed {len(chunks)} text chunks from '{source_name}'")
            except Exception as e:
                print(f"❌ Text indexing error: {e}")

    # ── Images ────────────────────────────────────────────────────────────────
    if image_bytes_list:
        from PIL import Image
        for idx, img_bytes in enumerate(image_bytes_list):
            try:
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                emb = embed_image(img)
                if not emb:
                    continue
                caption = f"[Image {idx+1} from {source_name}]"
                add_documents(
                    namespace,
                    [caption],
                    [{"source": source_name, "chunk_index": idx, "type": "image", "has_image": True}],
                )
                indexed = True
            except Exception as e:
                print(f"❌ Image indexing error (index {idx}): {e}")

    return indexed


# ──────────────────────────────────────────────────────────────────────────────
# 2. ANSWER FROM DOCUMENTS — retrieve + generate
# ──────────────────────────────────────────────────────────────────────────────

def answer_from_documents(query: str, session_id: str, user_id: str) -> dict:
    """
    Retrieve relevant chunks from the vector store and generate an answer.
    Injects standalone memory context so the model never loses history.
    Returns dict with keys: answer, confidence, sources
    """
    namespace = f"{user_id}_{session_id}"

    # Embed query
    try:
        query_embedding = embed_text(query, is_query=True)
    except Exception as e:
        print(f"❌ Query embedding error: {e}")
        return {"answer": "⚠️ Could not embed query.", "confidence": 0.0, "sources": []}

    # Retrieve relevant chunks
    results = search_documents_with_metadata(namespace, query_embedding, top_k=5)
    if not results:
        return {
            "answer": "I could not find relevant information in the uploaded documents. Please try rephrasing your question.",
            "confidence": 0.0,
            "sources": [],
        }

    context_parts = []
    sources = []
    for r in results:
        context_parts.append(r["text"])
        src = r.get("metadata", {}).get("source", "document")
        if src not in sources:
            sources.append(src)

    context = "\n\n---\n\n".join(context_parts)
    confidence = float(results[0].get("score", 0.5)) if results else 0.0

    # ── Inject standalone memory (so previous sessions are remembered) ────────
    standalone_ctx = get_standalone_context(session_id)

    # Load recent chat history for follow-up context
    history = get_chat_history(session_id, user_id)
    history_str = ""
    if history:
        recent = history[-6:]
        history_str = "\n".join(
            f"{m['role'].title()}: {m['content']}" for m in recent
        )

    prompt = f"""You are an expert document analysis assistant. Answer the user's question strictly based on the provided document context.

{f"Conversation memory from previous turns:{chr(10)}{standalone_ctx}{chr(10)}" if standalone_ctx else ""}
Document Context:
{context}

{"Previous conversation:" + chr(10) + history_str if history_str else ""}

User Question: {query}

Instructions:
- Answer only from the document context above.
- Use conversation memory above to understand context from prior questions.
- If the answer is not in the context, say "The document does not contain information about this topic."
- Be precise, clear and helpful.
- Cite relevant parts naturally.
"""

    messages = [{"role": "user", "content": prompt}]
    answer = generate_chat_response(messages)
    if not answer:
        answer = "⚠️ Could not generate an answer. Please try again."

    return {
        "answer": answer,
        "confidence": round(min(confidence, 1.0), 3),
        "sources": sources,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 3. SUMMARIZE DOCUMENTS
# ──────────────────────────────────────────────────────────────────────────────

def summarize_documents(session_id: str, user_id: str) -> str:
    """
    Retrieve a broad sample of indexed chunks and generate a document summary.
    """
    namespace = f"{user_id}_{session_id}"
    store = get_vector_store(namespace)
    if not store or store["index"].ntotal == 0:
        return "No documents are indexed in this session. Please upload a file first."

    texts = store.get("texts", [])
    if not texts:
        return "No text content found in the indexed documents."

    total = len(texts)
    step = max(1, total // 20)
    sampled = texts[::step][:20]
    combined = "\n\n---\n\n".join(sampled)

    prompt = f"""You are a document summarization expert.

Below is a sample of content extracted from a document. Provide:
1. A concise overall summary (2-3 paragraphs).
2. The key topics covered.
3. Any important facts or data points.

Document Content Sample:
{combined}

Provide a clear, structured summary."""

    summary = generate_chat_response([{"role": "user", "content": prompt}])
    if not summary:
        return "⚠️ Could not generate summary. Please try again."

    try:
        save_summary(session_id, user_id, "Document Summary", summary)
    except Exception:
        pass

    return summary


# ──────────────────────────────────────────────────────────────────────────────
# 4. GENERATE STANDALONE QUESTION + ANSWER SUMMARY
#    Called after every chat turn (Chat / QnA / NL2SQL modes)
# ──────────────────────────────────────────────────────────────────────────────

def generate_standalone_and_summary(
    user_question: str,
    assistant_answer: str,
    session_id: str,
    user_id: str,
    mode: str = "Chat",
) -> dict:
    """
    After every Q&A turn:
    1. Accumulates ALL previous standalone entries for the session.
    2. Generates a NEW standalone question that incorporates full conversation context.
    3. Stores the entry in standalone.db (username, session_id, standalone_question, standalone_answer).
    4. Returns the standalone_question and answer_summary for the frontend to display.

    This ensures the (N+1)th question always has full memory of the previous N turns.
    """
    result = generate_and_store_standalone(
        user_id=user_id,
        session_id=session_id,
        current_question=user_question,
        current_answer=assistant_answer,
        mode=mode,
        llm_fn=generate_chat_response,
    )

    return {
        "standalone_question": result.get("standalone_question", user_question),
        "answer_summary": result.get("standalone_answer", assistant_answer[:200]),
    }