# ingestion/chunking.py
"""
Split document text into overlapping word-level chunks.
"""

from typing import List
from utils.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split *text* into overlapping chunks of approximately *chunk_size* words.

    Parameters
    ----------
    text       : raw document text
    chunk_size : target number of words per chunk
    overlap    : number of words shared between consecutive chunks

    Returns
    -------
    List of chunk strings.
    """
    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    step = max(1, chunk_size - overlap)
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += step

    return chunks
