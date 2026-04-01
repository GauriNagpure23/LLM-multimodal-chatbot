"""
rag_pipeline.py — Core RAG functions used by main.py

Improvements:
- Multi-file per session: all files for a session are indexed under
  namespace = user_id_session_id  (unchanged key strategy, now enforced)
- Each chunk carries source_name metadata so we can filter by document
- Cross-document reasoning: if multiple docs match, answers cite both
- Source-specific querying: if user says "from <filename>" only that file is used
- Previous session restore: vector store persists to disk keyed by user+session
- Proper memory via standalone context injection
"""

import io
import json
import re
from typing import List, Optional

from backend.rag.vector_store import (
    add_documents,
    search_documents_with_metadata,
    search_documents_by_source,
    get_vector_store,
)
from backend.rag.embedder import embed_text, embed_image
from backend.core.chat_history_manager import get_chat_history, save_summary
from backend.llm.groq_client import generate_chat_response
from backend.core.standalone_manager import (
    generate_and_store_standalone,
    get_standalone_context,
)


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


# ────────────────────────────────────────────────────────────────────────────
# 1. PROCESS DOCUMENT — chunk + embed + store
#    Each chunk's metadata carries source_name so we can filter later.
# ────────────────────────────────────────────────────────────────────────────

def process_document(
    text: str,
    user_id: str,
    session_id: str,
    image_bytes_list: Optional[List[bytes]] = None,
    source_name: str = "document",
) -> bool:
    """
    Chunk text (and optionally embed images) and add them to the vector store.
    namespace = user_id_session_id ensures strict session isolation.
    source_name is stored in metadata for per-document filtering.
    Returns True if at least one chunk was indexed.
    """
    namespace = f"{user_id}_{session_id}"
    indexed = False

    # ── Text chunks ──────────────────────────────────────────────────────────
    if text and text.strip():
        chunks = _chunk_text(text)
        if chunks:
            metadatas = [
                {
                    "source": source_name,
                    "chunk_index": i,
                    "type": "text",
                    "user_id": user_id,
                    "session_id": session_id,
                }
                for i in range(len(chunks))
            ]
            try:
                add_documents(namespace, chunks, metadatas)
                indexed = True
                print(f"✅ Indexed {len(chunks)} text chunks from '{source_name}'")
            except Exception as e:
                print(f"❌ Text indexing error: {e}")

    # ── Images ───────────────────────────────────────────────────────────────
    if image_bytes_list:
        from PIL import Image as PILImage
        for idx, img_bytes in enumerate(image_bytes_list):
            try:
                img = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                emb = embed_image(img)
                if not emb:
                    continue
                caption = f"[Image {idx+1} from {source_name}]"
                add_documents(
                    namespace,
                    [caption],
                    [{
                        "source": source_name,
                        "chunk_index": idx,
                        "type": "image",
                        "has_image": True,
                        "user_id": user_id,
                        "session_id": session_id,
                    }],
                )
                indexed = True
            except Exception as e:
                print(f"❌ Image indexing error (index {idx}): {e}")

    return indexed


# ────────────────────────────────────────────────────────────────────────────
# helpers: detect if the query is targeting a specific file
# ────────────────────────────────────────────────────────────────────────────

def _detect_target_source(query: str, available_sources: List[str]) -> Optional[str]:
    """
    If the user writes something like "from report.pdf" or "in sales.xlsx"
    return that source name so we can filter the vector search.
    Returns None if no specific source is detected.
    """
    q_lower = query.lower()
    for src in available_sources:
        src_lower = src.lower()
        # Match "from <filename>" or "in <filename>" or just the filename itself
        patterns = [
            rf"\bfrom\s+{re.escape(src_lower)}\b",
            rf"\bin\s+{re.escape(src_lower)}\b",
            rf"\b{re.escape(src_lower)}\b",
        ]
        for pat in patterns:
            if re.search(pat, q_lower):
                return src
    return None


# ────────────────────────────────────────────────────────────────────────────
# 2. ANSWER FROM DOCUMENTS — retrieve + generate
# ────────────────────────────────────────────────────────────────────────────

def answer_from_documents(query: str, session_id: str, user_id: str) -> dict:
    """
    Retrieve relevant chunks and generate an answer.

    Key behaviors:
    - If user specifies a document (e.g. "from report.pdf"), only search that doc.
    - If multiple documents match, cite all of them and give per-source answers.
    - Injects standalone memory so history is always available.
    - Stores results keyed by namespace = user_id_session_id only.
    """
    namespace = f"{user_id}_{session_id}"

    # Embed query
    try:
        query_embedding = embed_text(query, is_query=True)
    except Exception as e:
        print(f"❌ Query embedding error: {e}")
        return {"answer": "⚠️ Could not embed query.", "confidence": 0.0, "sources": []}

    # Get all available sources in this session's vector store
    store = get_vector_store(namespace)
    all_sources = list({m.get("source", "") for m in store.get("metadatas", []) if m.get("source")})

    # Check if user is targeting a specific document
    target_source = _detect_target_source(query, all_sources)

    # Retrieve relevant chunks (optionally filtered by source)
    if target_source:
        results = search_documents_by_source(namespace, query_embedding, target_source, top_k=6)
        if not results:
            # Fall back to global search with a note
            results = search_documents_with_metadata(namespace, query_embedding, top_k=6)
    else:
        results = search_documents_with_metadata(namespace, query_embedding, top_k=8)

    if not results:
        return {
            "answer": (
                "I could not find relevant information in the uploaded documents. "
                "Please try rephrasing your question."
            ),
            "confidence": 0.0,
            "sources": [],
        }

    # Group results by source for cross-document reasoning
    source_groups: dict = {}
    for r in results:
        src = r.get("metadata", {}).get("source", "document")
        if src not in source_groups:
            source_groups[src] = []
        source_groups[src].append(r["text"])

    sources_found = list(source_groups.keys())
    confidence = float(results[0].get("score", 0.5)) if results else 0.0

    # Build context
    context_parts = []
    for src, chunks in source_groups.items():
        context_parts.append(f"### Source: {src}\n" + "\n\n".join(chunks))
    context = "\n\n---\n\n".join(context_parts)

    # Inject standalone memory
    standalone_ctx = get_standalone_context(session_id)

    # Recent chat history
    history = get_chat_history(session_id, user_id)
    history_str = ""
    if history:
        recent = history[-6:]
        history_str = "\n".join(f"{m['role'].title()}: {m['content']}" for m in recent)

    # Multi-source instruction
    multi_source_instruction = ""
    if len(source_groups) > 1 and not target_source:
        multi_source_instruction = (
            "\n- Multiple documents are provided. If both contain relevant info, "
            "answer from EACH and clearly label which answer comes from which source."
            "\n- If the user asks about a specific file, focus only on that file."
        )

    target_instruction = ""
    if target_source:
        target_instruction = f"\n- The user specifically asked about '{target_source}'. Focus ONLY on that document."

    prompt = f"""You are an expert document analysis assistant.

{f"Conversation memory from previous turns:{chr(10)}{standalone_ctx}{chr(10)}" if standalone_ctx else ""}

Document Context (grouped by source):

{context}

{f"Previous conversation:{chr(10)}{history_str}" if history_str else ""}

User Question: {query}

Instructions:
- Answer only from the document context above.
- Use conversation memory to understand context from prior questions.
- If the answer is not in the context, say "The document does not contain information about this topic."
- Be precise, clear, and helpful.
- Cite which document each piece of information comes from.{multi_source_instruction}{target_instruction}
"""

    messages = [{"role": "user", "content": prompt}]
    answer = generate_chat_response(messages)

    if not answer:
        answer = "⚠️ Could not generate an answer. Please try again."

    return {
        "answer": answer,
        "confidence": round(min(confidence, 1.0), 3),
        "sources": sources_found,
    }


# ────────────────────────────────────────────────────────────────────────────
# 3. SUMMARIZE DOCUMENTS
# ────────────────────────────────────────────────────────────────────────────

def summarize_documents(session_id: str, user_id: str) -> str:
    namespace = f"{user_id}_{session_id}"
    store = get_vector_store(namespace)
    if not store or store["index"].ntotal == 0:
        return "No documents are indexed in this session. Please upload a file first."

    texts = store.get("texts", [])
    metadatas = store.get("metadatas", [])

    if not texts:
        return "No text content found in the indexed documents."

    # Group by source for per-document summary
    source_groups: dict = {}
    for t, m in zip(texts, metadatas):
        src = m.get("source", "document") if isinstance(m, dict) else "document"
        if src not in source_groups:
            source_groups[src] = []
        source_groups[src].append(t)

    summaries = []
    for src, chunks in source_groups.items():
        total = len(chunks)
        step = max(1, total // 15)
        sampled = chunks[::step][:15]
        combined = "\n\n---\n\n".join(sampled)

        prompt = f"""You are a document summarization expert. Summarize the document named '{src}'.

Content sample:
{combined}

Provide:
1. A concise overall summary (2–3 paragraphs).
2. The key topics covered.
3. Any important facts or data points."""

        summary = generate_chat_response([{"role": "user", "content": prompt}])
        if summary:
            summaries.append(f"## 📄 {src}\n{summary}")

    if not summaries:
        return "⚠️ Could not generate summary. Please try again."

    full_summary = "\n\n---\n\n".join(summaries)

    try:
        save_summary(session_id, user_id, "Document Summary", full_summary)
    except Exception:
        pass

    return full_summary


# ────────────────────────────────────────────────────────────────────────────
# 4. GENERATE STANDALONE QUESTION + ANSWER SUMMARY
# ────────────────────────────────────────────────────────────────────────────

def generate_standalone_and_summary(
    user_question: str,
    assistant_answer: str,
    session_id: str,
    user_id: str,
    mode: str = "Chat",
) -> dict:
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