# backend/rag/chunking.py
import re

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """
    Split text into overlapping chunks, trying to respect sentence boundaries.
    """
    if not text:
        return []

    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]

        # Prefer ending at last sentence
        last_period = chunk.rfind(".")
        if last_period != -1 and last_period > (chunk_size // 4):
            chunk = chunk[:last_period + 1]

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        start += (chunk_size - overlap)

    return chunks