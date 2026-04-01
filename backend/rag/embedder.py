# backend/rag/embedder.py
"""
Embedder — loads models once at module level (no Streamlit cache).
Works in both Streamlit and FastAPI contexts.
"""

from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
from typing import List, Union
import torch
import threading
import numpy as np
import functools

# ============================================================
# ⚡ DEVICE SETUP
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# ⚡ LAZY SINGLETON LOADERS
# ============================================================

_text_model = None
_text_model_lock = threading.Lock()

_clip_model = None
_clip_processor = None
_clip_lock = threading.Lock()


def get_text_model() -> SentenceTransformer:
    global _text_model
    if _text_model is None:
        with _text_model_lock:
            if _text_model is None:
                # Try Streamlit cache first (when running in Streamlit)
                try:
                    import streamlit as st
                    @st.cache_resource(show_spinner=False)
                    def _load():
                        m = SentenceTransformer("BAAI/bge-small-en")
                        m.to(DEVICE)
                        return m
                    _text_model = _load()
                except Exception:
                    m = SentenceTransformer("BAAI/bge-small-en")
                    m.to(DEVICE)
                    _text_model = m
    return _text_model


def get_clip_model():
    global _clip_model, _clip_processor
    if _clip_model is None:
        with _clip_lock:
            if _clip_model is None:
                try:
                    import streamlit as st
                    @st.cache_resource(show_spinner=False)
                    def _load():
                        m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
                        p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                        return m, p
                    _clip_model, _clip_processor = _load()
                except Exception:
                    _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
                    _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _clip_model, _clip_processor


# ============================================================
# 🧠 INSTRUCTION HELPER
# ============================================================

def _add_instruction(text: Union[str, List[str]], is_query: bool = False):
    if isinstance(text, str):
        text = text.strip()
        return (
            f"Represent this sentence for searching relevant passages: {text}"
            if is_query
            else f"Represent this document for retrieval: {text}"
        )
    elif isinstance(text, list):
        return [
            (f"Represent this sentence for searching relevant passages: {str(t).strip()}"
             if is_query
             else f"Represent this document for retrieval: {str(t).strip()}")
            for t in text
        ]
    return text


# ============================================================
# 🧠 EMBED TEXT
# ============================================================

def embed_text(text: Union[str, List[str]], is_query: bool = False) -> Union[List[float], List[List[float]]]:
    model = get_text_model()
    text = _add_instruction(text, is_query=is_query)
    try:
        if isinstance(text, str):
            emb = model.encode(text, normalize_embeddings=True, device=DEVICE)
            return emb.tolist()
        elif isinstance(text, list):
            emb_list = model.encode(text, normalize_embeddings=True, batch_size=32, device=DEVICE)
            return [e.tolist() for e in emb_list]
        else:
            raise ValueError("Input must be a string or list of strings")
    except Exception as e:
        print("❌ Text embedding error:", e)
        return [] if isinstance(text, list) else []


# ============================================================
# 🖼 EMBED SINGLE IMAGE
# ============================================================

def embed_image(image_input: Union[str, Image.Image], async_mode=False) -> List[float]:
    if isinstance(image_input, str):
        image_input = Image.open(image_input).convert("RGB")
    elif not isinstance(image_input, Image.Image):
        raise ValueError("image_input must be a path or PIL.Image")

    def _run_embedding(img):
        model, processor = get_clip_model()
        inputs = processor(images=img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        return emb[0].cpu().numpy().tolist()

    if async_mode:
        result = []

        def worker():
            result.append(_run_embedding(image_input))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        t.join()
        return result[0] if result else []
    else:
        return _run_embedding(image_input)


# ============================================================
# 🖼 EMBED MULTIPLE IMAGES (BATCH)
# ============================================================

def embed_images_batch(images: List[Union[str, Image.Image]], async_mode=False) -> List[List[float]]:
    pil_images = [
        Image.open(img).convert("RGB") if isinstance(img, str) else img
        for img in images
    ]
    model, processor = get_clip_model()

    def _run_batch(imgs):
        inputs = processor(images=imgs, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        return [e.cpu().numpy().tolist() for e in emb]

    if async_mode:
        result = []

        def worker():
            result.extend(_run_batch(pil_images))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        t.join()
        return result
    else:
        return _run_batch(pil_images)