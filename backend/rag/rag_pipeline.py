"""
rag_pipeline.py  —  Fast RAG pipeline with parallel embedding + caching
"""

import concurrent.futures
from typing import List, Optional
from backend.rag.chunking import chunk_text
from backend.rag.embedder import embed_text
from backend.rag.vector_store import (
    add_documents,
    get_vector_store,
    save_vector_store,
    search_documents_with_metadata,
)
from backend.llm.groq_client import generate_chat_response
from backend.core.chat_history_manager import get_last_messages
from frontend.utils.confidence_score import calculate_confidence
import numpy as np

# ── Config ────────────────────────────────────────────────────
TOP_K = 5
MIN_CHUNK_LEN = 40
BATCH_SIZE = 64           # embed in large batches for speed
MAX_CONTEXT_CHARS = 6000  # truncate context to avoid token limits

# ── Indexing ──────────────────────────────────────────────────

def process_document(
    text: str,
    user_id: str,
    session_id: str,
    image_bytes_list: Optional[List[bytes]] = None,
    source_name: str = "document",
) -> bool:
    """
    Chunk → embed (batch) → store. Returns True on success.
    Uses the composite namespace user_id + session_id so documents are
    per-user and per-session.
    """
    namespace = f"{user_id}_{session_id}"

    # ── Text chunks ───────────────────────────────────────────
    chunks = chunk_text(text) if text and len(text.strip()) > 20 else []

    # Filter very short chunks
    chunks = [c for c in chunks if len(c) >= MIN_CHUNK_LEN]

    if not chunks:
        print(f"⚠️ No usable chunks from {source_name}")
        return False

    metadatas = [{"source": source_name, "chunk": i} for i in range(len(chunks))]

    # ── Batch embed + store ───────────────────────────────────
    try:
        # Embed in one large batch (much faster than one-by-one)
        for start in range(0, len(chunks), BATCH_SIZE):
            batch_texts = chunks[start : start + BATCH_SIZE]
            batch_meta = metadatas[start : start + BATCH_SIZE]
            add_documents(namespace, batch_texts, batch_meta)

    except Exception as e:
        print("❌ Indexing error:", e)
        return False

    # ── Vision descriptions (parallel) ───────────────────────
    if image_bytes_list:
        _index_images_parallel(image_bytes_list, namespace, source_name)

    print(f"✅ Indexed {len(chunks)} chunks from {source_name}")
    return True


def _index_images_parallel(image_bytes_list, namespace, source_name):
    """Analyze images in parallel threads and add descriptions to the store."""
    from backend.rag.vision_processor import analyze_image

    def _analyze(args):
        idx, img_bytes = args
        try:
            desc = analyze_image(img_bytes)
            if desc and len(desc) >= MIN_CHUNK_LEN:
                return desc, {"source": source_name, "chunk": f"img_{idx}", "type": "image"}
        except Exception as e:
            print(f"Vision analysis error (img {idx}):", e)
        return None, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_analyze, enumerate(image_bytes_list[:10])))

    img_texts, img_metas = [], []
    for desc, meta in results:
        if desc and meta:
            img_texts.append(desc)
            img_metas.append(meta)

    if img_texts:
        add_documents(namespace, img_texts, img_metas)


# ── Retrieval ─────────────────────────────────────────────────

def answer_from_documents(
    query: str,
    session_id: str,
    user_id: str,
) -> dict:
    """
    Retrieve relevant chunks → build prompt → call LLM.
    Returns {answer, confidence, sources}.
    """
    namespace = f"{user_id}_{session_id}"
    store = get_vector_store(namespace)

    if store["index"].ntotal == 0:
        return {
            "answer": "⚠️ No documents indexed yet. Please upload a file first.",
            "confidence": 0.0,
            "sources": [],
        }

    # ── Embed query (fast, single vector) ────────────────────
    try:
        q_emb = embed_text(query, is_query=True)
        if not q_emb:
            raise ValueError("Empty embedding")
    except Exception as e:
        return {"answer": f"Embedding error: {e}", "confidence": 0.1, "sources": []}

    # ── Retrieve top-K ────────────────────────────────────────
    results = search_documents_with_metadata(namespace, q_emb, top_k=TOP_K)

    if not results:
        return {
            "answer": "I could not find relevant information in the uploaded documents.",
            "confidence": 0.15,
            "sources": [],
        }

    # ── Build context ─────────────────────────────────────────
    context_parts = []
    sources = set()
    total_chars = 0

    for r in results:
        chunk = r["text"]
        src = r.get("metadata", {}).get("source", "document")
        sources.add(src)
        if total_chars + len(chunk) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(f"[Source: {src}]\n{chunk}")
        total_chars += len(chunk)

    context = "\n\n---\n\n".join(context_parts)

    # ── Recent chat history ───────────────────────────────────
    history = get_last_messages(session_id, user_id, limit=4)
    history_text = ""
    if history:
        history_text = "\n".join(
            f"{m['role'].title()}: {m['content']}" for m in history
        )

    # ── Prompt ────────────────────────────────────────────────
    system = (
        "You are a precise document QA assistant. "
        "Answer ONLY from the provided document context. "
        "If the answer is not in the context, say 'I couldn't find that in the documents.' "
        "Be concise and cite the source when possible."
    )

    # ✅ FIX APPLIED HERE ONLY
    history_section = 'Recent conversation:\n' + history_text if history_text else ''

    user_prompt = f"""Context from documents:
{context}

{history_section}

Question: {query}

Answer based on the context above:"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]

    try:
        answer = generate_chat_response(messages)
    except Exception as e:
        answer = f"LLM error: {e}"

    confidence = calculate_confidence(answer, query)

    return {
        "answer": answer or "No answer generated.",
        "confidence": confidence,
        "sources": list(sources),
    }


# ── Multi-file aware retrieval ────────────────────────────────

def answer_from_multiple_documents(
    query: str,
    session_id: str,
    user_id: str,
) -> dict:
    """Same as answer_from_documents — namespace already merges all files per session."""
    return answer_from_documents(query, session_id, user_id)


# ── Summarization ─────────────────────────────────────────────

def summarize_documents(session_id: str, user_id: str) -> str:
    """
    Generate a summary of all indexed documents in the session.
    """
    namespace = f"{user_id}_{session_id}"
    store = get_vector_store(namespace)

    if store["index"].ntotal == 0:
        return "No documents to summarize."

    # Use all stored text chunks (up to limit)
    all_texts = store.get("texts", [])
    combined = " ".join(all_texts)[:MAX_CONTEXT_CHARS * 2]

    if not combined.strip():
        return "No meaningful content found."

    prompt = f"""Summarize the following document content clearly and concisely.
Include: main topics, key points, and important data/facts.

Document content:
{combined}

Provide a structured summary with bullet points:"""

    messages = [{"role": "user", "content": prompt}]
    return generate_chat_response(messages) or "Summary generation failed."