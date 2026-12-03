"""Retrieval over a knowledge base (the ``content`` of a WeniEval row, or a store FAQ).

Uses the fixed-size chunker chosen in section 4 of notebook 02 (400 characters, overlap
100): on FAQs it ties with one-chunk-per-question in quality and uses fewer tokens, and
unlike it, it also works on running text.
"""
from __future__ import annotations

import numpy as np

CHUNK_CHARS = 400
CHUNK_OVERLAP = 100
TOP_K = 3


def fixed_chunks(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Windows of ``size`` characters, each one starting ``size - overlap`` characters after the previous."""
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]


class KnowledgeBase:
    """Chunks of one document and their Sentence-BERT embeddings, built once."""

    def __init__(self, text: str, embedder):
        self.embedder = embedder
        self.chunks = fixed_chunks(text)
        self.embeddings = embedder.encode(self.chunks, normalize_embeddings=True)

    def retrieve(self, question: str, k: int = TOP_K) -> list[str]:
        sims = self.embeddings @ self.embedder.encode(question, normalize_embeddings=True)
        return [self.chunks[i] for i in np.argsort(-sims)[:k]]
