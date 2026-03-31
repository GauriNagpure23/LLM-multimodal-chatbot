# backend/rag/vector_store.py

import os
import pickle
from typing import List, Dict, Any
import faiss
import numpy as np

# ============================================================
# 🔹 CONFIGURATION
# ============================================================
VECTOR_STORE_DIR = os.path.join(os.path.dirname(__file__), "vector_db")
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

EMBED_DIM = 384


# ============================================================
# 📝 PATH HELPER
# ============================================================
def vector_store_path(session_id: str) -> str:
    return os.path.join(VECTOR_STORE_DIR, f"{str(session_id)}_faiss.pkl")


# ============================================================
# ⚡ LOAD OR CREATE STORE (COSINE SIMILARITY)
# ============================================================
def get_vector_store(session_id: str) -> Dict[str, Any]:

    path = vector_store_path(session_id)

    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                store = pickle.load(f)

            if not isinstance(store, dict):
                raise ValueError

            return store

        except Exception as e:
            print("❌ Corrupted store, recreating:", e)

    # 🔥 USE INNER PRODUCT (COSINE)
    index = faiss.IndexFlatIP(EMBED_DIM)

    return {
        "index": index,
        "texts": [],
        "metadatas": []
    }


# ============================================================
# 💾 SAVE STORE
# ============================================================
def save_vector_store(session_id: str, store: Dict[str, Any]):
    try:
        with open(vector_store_path(session_id), "wb") as f:
            pickle.dump(store, f)
    except Exception as e:
        print("❌ Save error:", e)


# ============================================================
# 🔧 NORMALIZE (CRITICAL FOR COSINE)
# ============================================================
def normalize(vectors: np.ndarray):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


# ============================================================
# 🚀 ADD DOCUMENTS (IMPROVED)
# ============================================================
def add_documents(session_id: str, texts: List[str], metadatas: List[Dict[str, Any]]):

    from backend.rag.embedder import embed_text

    if not texts or not metadatas:
        return

    store = get_vector_store(session_id)

    cleaned_texts = []
    cleaned_meta = []

    for t, m in zip(texts, metadatas):

        if not isinstance(t, str):
            t = str(t)

        t = t.strip()

        # 🔥 stronger filtering
        if len(t) < 40:
            continue

        cleaned_texts.append(t)
        cleaned_meta.append(m if isinstance(m, dict) else {})

    if not cleaned_texts:
        return

    try:
        embeddings = embed_text(cleaned_texts)
        embeddings = np.array(embeddings, dtype="float32")

        # 🔥 normalize for cosine similarity
        embeddings = normalize(embeddings)

    except Exception as e:
        print("❌ Embedding error:", e)
        return

    if embeddings.shape[1] != EMBED_DIM:
        print("❌ Dimension mismatch")
        return

    try:
        store["index"].add(embeddings)
    except Exception as e:
        print("❌ FAISS add error:", e)
        return

    store["texts"].extend(cleaned_texts)
    store["metadatas"].extend(cleaned_meta)

    save_vector_store(session_id, store)


# ============================================================
# 🔍 SEARCH WITH METADATA (HIGH ACCURACY)
# ============================================================
def search_documents_with_metadata(
    session_id: str,
    query_embedding: List[float],
    top_k: int = 5
) -> List[Dict[str, Any]]:

    store = get_vector_store(session_id)

    if store["index"].ntotal == 0:
        return []

    try:
        query_np = np.array(query_embedding, dtype="float32").reshape(1, -1)

        # 🔥 normalize query
        query_np = normalize(query_np)

        scores, indices = store["index"].search(query_np, top_k * 2)

    except Exception as e:
        print("❌ Search error:", e)
        return []

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0 or idx >= len(store["texts"]):
            continue

        # 🔥 FILTER LOW QUALITY RESULTS
        if score < 0.2:
            continue

        text = store["texts"][idx]
        metadata = store["metadatas"][idx]

        results.append({
            "text": text,
            "metadata": metadata,
            "score": float(score)
        })

    # 🔥 SORT BEST FIRST
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    # 🔥 REMOVE DUPLICATES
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