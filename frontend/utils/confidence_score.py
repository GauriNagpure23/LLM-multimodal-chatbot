"""
confidence_score.py  —  Simple confidence scoring for RAG responses
"""

import re
from difflib import SequenceMatcher


def _normalize(text: str) -> str:
    """Lowercase and remove extra spaces"""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _similarity(a: str, b: str) -> float:
    """Compute similarity between two strings"""
    return SequenceMatcher(None, a, b).ratio()


def calculate_confidence(answer: str, query: str) -> float:
    """
    Returns a confidence score between 0 and 1 based on:
    - Query-answer similarity
    - Answer length
    - Presence of uncertainty phrases
    """

    if not answer or not answer.strip():
        return 0.0

    answer_clean = _normalize(answer)
    query_clean = _normalize(query)

    # ── 1. Similarity score ─────────────────────────────
    similarity_score = _similarity(answer_clean, query_clean)

    # ── 2. Length score (penalize very short answers) ───
    length = len(answer_clean.split())
    if length < 5:
        length_score = 0.2
    elif length < 15:
        length_score = 0.5
    else:
        length_score = 1.0

    # ── 3. Uncertainty penalty ──────────────────────────
    uncertain_phrases = [
        "i don't know",
        "not sure",
        "cannot find",
        "no information",
        "couldn't find",
        "no relevant",
    ]

    penalty = 0.0
    for phrase in uncertain_phrases:
        if phrase in answer_clean:
            penalty = 0.5
            break

    # ── Final score ─────────────────────────────────────
    score = (0.6 * similarity_score) + (0.4 * length_score)
    score = score * (1 - penalty)

    # Clamp between 0 and 1
    return round(max(0.0, min(1.0, score)), 3)