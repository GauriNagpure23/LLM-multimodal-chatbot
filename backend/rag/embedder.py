# backend/rag/embedder.py
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
from typing import List, Union
import torch
import threading
import numpy as np

# ============================================================
# ⚡ DEVICE SETUP
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# ⚡ LOAD TEXT MODEL (BGE) ONCE - LAZY + CACHED
# ============================================================
@st.cache_resource(show_spinner=False)
def get_text_model() -> SentenceTransformer:
    """
    Load and cache the BGE SentenceTransformer model.
    Using the small model for instant startup.
    """
    model = SentenceTransformer("BAAI/bge-small-en")  # small for speed
    model.to(DEVICE)
    return model

# ============================================================
# ⚡ LOAD CLIP MODEL ONCE - LAZY + CACHED
# ============================================================
@st.cache_resource(show_spinner=False)
def get_clip_model():
    """
    Load and cache CLIP model + processor for image embeddings.
    """
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

# ============================================================
# 🧠 HELPER: ADD INSTRUCTION FOR TEXT EMBEDDINGS
# ============================================================
def _add_instruction(text: Union[str, List[str]], is_query: bool = False):
    """
    Add instruction for BGE embeddings to boost retrieval quality.
    """
    if isinstance(text, str):
        text = text.strip()
        return f"Represent this sentence for searching relevant passages: {text}" if is_query else f"Represent this document for retrieval: {text}"

    elif isinstance(text, list):
        processed = []
        for t in text:
            t = str(t).strip()
            processed.append(f"Represent this sentence for searching relevant passages: {t}" if is_query else f"Represent this document for retrieval: {t}")
        return processed

    return text

# ============================================================
# 🧠 EMBED TEXT
# ============================================================
def embed_text(text: Union[str, List[str]], is_query: bool = False) -> Union[List[float], List[List[float]]]:
    """
    Generate embeddings for text using BGE model.
    """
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
    """
    Generate embedding for a single image using CLIP.
    Can run in async mode to avoid blocking.
    """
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
        t.join()  # Optional: can remove join for fully async
        return result[0] if result else []
    else:
        return _run_embedding(image_input)

# ============================================================
# 🖼 EMBED MULTIPLE IMAGES (BATCH)
# ============================================================
def embed_images_batch(images: List[Union[str, Image.Image]], async_mode=False) -> List[List[float]]:
    """
    Embed multiple images efficiently in batch.
    """
    pil_images = [Image.open(img).convert("RGB") if isinstance(img, str) else img for img in images]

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
        t.join()  # Optional: remove join for full async
        return result
    else:
        return _run_batch(pil_images)