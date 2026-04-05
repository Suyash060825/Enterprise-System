# vector_store/faiss_index.py
"""
FAISS index lifecycle management: create, populate, persist, reload.
"""

import os
import numpy as np
import faiss

from utils.config import EMBEDDING_DIM, INDEX_PATH


def create_index(dim: int = EMBEDDING_DIM) -> faiss.IndexFlatIP:
    """
    Create a new inner-product (cosine when vectors are L2-normalised) index.

    Returns
    -------
    faiss.IndexFlatIP
    """
    index = faiss.IndexFlatIP(dim)
    print(f"[faiss] created IndexFlatIP with dim={dim}")
    return index


def add_vectors(index: faiss.IndexFlatIP, vectors: np.ndarray) -> None:
    """
    Add *vectors* (shape [n, dim], float32) to *index* in place.
    """
    assert vectors.dtype == np.float32, "vectors must be float32"
    index.add(vectors)
    print(f"[faiss] added {vectors.shape[0]} vectors — total: {index.ntotal}")


def save_index(index: faiss.IndexFlatIP, path: str = INDEX_PATH) -> None:
    """Serialise the FAISS index to *path*."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)
    print(f"[faiss] index saved → {path}")


def load_index(path: str = INDEX_PATH) -> faiss.IndexFlatIP:
    """Deserialise a FAISS index from *path*."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"FAISS index not found at: {path}")
    index = faiss.read_index(path)
    print(f"[faiss] index loaded ← {path}  (ntotal={index.ntotal})")
    return index
