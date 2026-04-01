# backend/rag/vector_store.py
"""
Vector store with per-user, per-session storage.
Files stored at: database/vector_db/{user_id}/{session_id}/vectors.pkl
"""

import os
import pickle
from typing import List, Dict, Any

import faiss
import numpy as np

# ============================================================
# 🔹 CONFIGURATION
# Base: <project_root>/database/vector_db/<user_id>/<session_id>/vectors.pkl
# ============================================================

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
    Split on first underscore sequence that separates a UUID from UUID.
    Since both user_id and session_id are UUIDs (contain hyphens), split on first '_' after UUID pattern.
    """
    # UUIDs are 36 chars with hyphens. user_id is first 36 chars if UUID.
    # Robust: split at position 36 (UUID length) + 1 underscore
    if len(namespace) > 37 and namespace[36] == "_":
        return namespace[:36], namespace[37:]
    # fallback: split on first underscore
    parts = namespace.split("_", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (namespace, "default")


def _store_dir(namespace: str) -> str:
    user_id, session_id = _parse_namespace(namespace)
    d = os.path.join(VECTOR_DB_BASE, str(user_id), str(session_id))
    os.makedirs(d, exist_ok=True)
    return d


def vector_store_path(namespace: str) -> str:
    return os.path.join(_store_dir(namespace), "vectors.pkl")


# ============================================================
# ⚡ LOAD OR CREATE STORE (COSINE SIMILARITY)
# ============================================================

def get_vector_store(namespace: str) -> Dict[str, Any]:
    path = vector_store_path(namespace)
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                store = pickle.load(f)
            if not isinstance(store, dict):
                raise ValueError("Invalid store format")
            # Ensure required keys exist
            if "index" not in store:
                raise ValueError("Missing index")
            return store
        except Exception as e:
            print("❌ Corrupted store, recreating:", e)

    index = faiss.IndexFlatIP(EMBED_DIM)
    return {
        "index": index,
        "texts": [],
        "metadatas": [],
    }


# ============================================================
# 💾 SAVE STORE
# ============================================================

def save_vector_store(namespace: str, store: Dict[str, Any]):
    try:
        with open(vector_store_path(namespace), "wb") as f:
            pickle.dump(store, f)
    except Exception as e:
        print("❌ Save error:", e)


# ============================================================
# 🗑️ DELETE STORE
# ============================================================

def delete_vector_store(namespace: str):
    path = vector_store_path(namespace)
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception as e:
            print("❌ Delete vector store error:", e)


# ============================================================
# 🔧 NORMALIZE (for cosine similarity with IndexFlatIP)
# ============================================================

def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


# ============================================================
# 🚀 ADD DOCUMENTS
# ============================================================

def add_documents(namespace: str, texts: List[str], metadatas: List[Dict[str, Any]]):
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
        print("❌ Dimension mismatch")
        return

    try:
        store["index"].add(embeddings)
    except Exception as e:
        print("❌ FAISS add error:", e)
        return

    store["texts"].extend(cleaned_texts)
    store["metadatas"].extend(cleaned_meta)
    save_vector_store(namespace, store)


# ============================================================
# 🔍 SEARCH WITH METADATA
# ============================================================

def search_documents_with_metadata(
    namespace: str,
    query_embedding: List[float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    store = get_vector_store(namespace)
    if store["index"].ntotal == 0:
        return []

    try:
        query_np = np.array(query_embedding, dtype="float32").reshape(1, -1)
        query_np = normalize(query_np)
        scores, indices = store["index"].search(query_np, min(top_k * 2, store["index"].ntotal))
    except Exception as e:
        print("❌ Search error:", e)
        return []

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(store["texts"]):
            continue
        if score < 0.2:
            continue
        results.append({
            "text": store["texts"][idx],
            "metadata": store["metadatas"][idx],
            "score": float(score),
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    # Remove duplicates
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