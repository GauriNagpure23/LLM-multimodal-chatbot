"""
vector_store.py — Per-user, per-session FAISS vector store.

Storage layout:
  database/vector_db/<user_id>/<session_id>/vectors.pkl

Each session has its own isolated store. Loading a previous session
automatically restores its vectors (including all uploaded files).

New: search_documents_by_source() — filter search to a single document.
"""

import os
import pickle
from typing import List, Dict, Any, Optional

import faiss
import numpy as np


def _project_root() -> str:
    current = os.path.abspath(os.path.dirname(__file__))
    for _ in range(10):
        if os.path.exists(os.path.join(current, "database")) and \
           os.path.exists(os.path.join(current, "backend")):
            return current
        current = os.path.dirname(current)
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


VECTOR_DB_BASE = os.path.join(_project_root(), "database", "vector_db")
os.makedirs(VECTOR_DB_BASE, exist_ok=True)

EMBED_DIM = 384


def _parse_namespace(namespace: str):
    """
    namespace is '{user_id}_{session_id}'.
    Both UUIDs are 36 chars. Split at position 37.
    """
    if len(namespace) > 37 and namespace[36] == "_":
        return namespace[:36], namespace[37:]
    parts = namespace.split("_", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (namespace, "default")


def _store_dir(namespace: str) -> str:
    user_id, session_id = _parse_namespace(namespace)
    d = os.path.join(VECTOR_DB_BASE, str(user_id), str(session_id))
    os.makedirs(d, exist_ok=True)
    return d


def vector_store_path(namespace: str) -> str:
    return os.path.join(_store_dir(namespace), "vectors.pkl")


# ── Load or create ───────────────────────────────────────────────────────────

def _empty_store() -> Dict[str, Any]:
    return {
        "index": faiss.IndexFlatIP(EMBED_DIM),
        "texts": [],
        "metadatas": [],
    }


def get_vector_store(namespace: str) -> Dict[str, Any]:
    path = vector_store_path(namespace)
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                store = pickle.load(f)
            if not isinstance(store, dict) or "index" not in store:
                raise ValueError("Invalid store format")
            # Ensure all keys exist
            store.setdefault("texts", [])
            store.setdefault("metadatas", [])
            return store
        except Exception as e:
            print("❌ Corrupted vector store, recreating:", e)
    return _empty_store()


# ── Save ─────────────────────────────────────────────────────────────────────

def save_vector_store(namespace: str, store: Dict[str, Any]):
    try:
        with open(vector_store_path(namespace), "wb") as f:
            pickle.dump(store, f)
    except Exception as e:
        print("❌ Save vector store error:", e)


# ── Delete ───────────────────────────────────────────────────────────────────

def delete_vector_store(namespace: str):
    path = vector_store_path(namespace)
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception as e:
            print("❌ Delete vector store error:", e)


# ── Normalize (cosine sim via IndexFlatIP) ───────────────────────────────────

def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


# ── Add documents ─────────────────────────────────────────────────────────────

def add_documents(namespace: str, texts: List[str], metadatas: List[Dict[str, Any]]):
    """
    Embed and add documents to the namespace's vector store.
    Metadata MUST include 'source' for per-document filtering.
    """
    from backend.rag.embedder import embed_text

    if not texts or not metadatas:
        return

    store = get_vector_store(namespace)

    cleaned_texts = []
    cleaned_meta = []
    for t, m in zip(texts, metadatas):
        if not isinstance(t, str):
            t = str(t)
        t = t.strip()
        if len(t) < 40:
            continue
        cleaned_texts.append(t)
        cleaned_meta.append(m if isinstance(m, dict) else {})

    if not cleaned_texts:
        return

    try:
        embeddings = embed_text(cleaned_texts)
        embeddings = np.array(embeddings, dtype="float32")
        embeddings = normalize(embeddings)
    except Exception as e:
        print("❌ Embedding error:", e)
        return

    if embeddings.ndim != 2 or embeddings.shape[1] != EMBED_DIM:
        print(f"❌ Dimension mismatch: got {embeddings.shape}, expected (n, {EMBED_DIM})")
        return

    try:
        store["index"].add(embeddings)
    except Exception as e:
        print("❌ FAISS add error:", e)
        return

    store["texts"].extend(cleaned_texts)
    store["metadatas"].extend(cleaned_meta)
    save_vector_store(namespace, store)


# ── Search (global) ──────────────────────────────────────────────────────────

def search_documents_with_metadata(
    namespace: str,
    query_embedding: List[float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Search all documents in a session's namespace."""
    store = get_vector_store(namespace)
    if store["index"].ntotal == 0:
        return []

    try:
        query_np = np.array(query_embedding, dtype="float32").reshape(1, -1)
        query_np = normalize(query_np)
        k = min(top_k * 2, store["index"].ntotal)
        scores, indices = store["index"].search(query_np, k)
    except Exception as e:
        print("❌ Search error:", e)
        return []

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(store["texts"]):
            continue
        if score < 0.15:
            continue
        results.append({
            "text": store["texts"][idx],
            "metadata": store["metadatas"][idx] if idx < len(store["metadatas"]) else {},
            "score": float(score),
        })

    # Sort by score, deduplicate
    results.sort(key=lambda x: x["score"], reverse=True)
    seen = set()
    final = []
    for r in results:
        if r["text"] in seen:
            continue
        seen.add(r["text"])
        final.append(r)
        if len(final) >= top_k:
            break

    return final


# ── Search (per source / document) ──────────────────────────────────────────

def search_documents_by_source(
    namespace: str,
    query_embedding: List[float],
    source_name: str,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """
    Search only chunks that belong to a specific source document.
    Falls back to global search if source not found.
    """
    store = get_vector_store(namespace)
    if store["index"].ntotal == 0:
        return []

    # Find indices that belong to the target source
    source_indices = [
        i for i, m in enumerate(store["metadatas"])
        if isinstance(m, dict) and m.get("source", "").lower() == source_name.lower()
    ]

    if not source_indices:
        # Source not found — fall back to global search
        return search_documents_with_metadata(namespace, query_embedding, top_k)

    # Retrieve all candidate results
    try:
        query_np = np.array(query_embedding, dtype="float32").reshape(1, -1)
        query_np = normalize(query_np)
        k = min(store["index"].ntotal, max(top_k * 4, 20))
        scores, indices = store["index"].search(query_np, k)
    except Exception as e:
        print("❌ Source search error:", e)
        return []

    source_set = set(source_indices)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx not in source_set:
            continue
        if score < 0.10:
            continue
        results.append({
            "text": store["texts"][idx],
            "metadata": store["metadatas"][idx] if idx < len(store["metadatas"]) else {},
            "score": float(score),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    seen = set()
    final = []
    for r in results:
        if r["text"] in seen:
            continue
        seen.add(r["text"])
        final.append(r)
        if len(final) >= top_k:
            break

    return final


# ── List sources in a namespace ──────────────────────────────────────────────

def list_sources(namespace: str) -> List[str]:
    """Return all unique source document names in this namespace."""
    store = get_vector_store(namespace)
    sources = set()
    for m in store.get("metadatas", []):
        if isinstance(m, dict) and m.get("source"):
            sources.add(m["source"])
    return sorted(sources)