# embeddings/embedding_model.py
"""
Sentence-Transformer embedding model loader and single-text encoder.
"""

from typing import List
import numpy as np
from utils.config import EMBEDDING_MODEL_NAME

_model = None  # module-level singleton


def load_embedding_model():
    """
    Load the SentenceTransformer model (singleton — loads once per process).

    Returns
    -------
    SentenceTransformer instance.
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print(f"[embeddings] loading model: {EMBEDDING_MODEL_NAME}")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def generate_embedding(text: str) -> np.ndarray:
    """
    Encode a single string and return its embedding as a 1-D numpy array.

    Parameters
    ----------
    text : input string

    Returns
    -------
    np.ndarray of shape (embedding_dim,)
    """
    model = load_embedding_model()
    vector = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return vector.astype(np.float32)
