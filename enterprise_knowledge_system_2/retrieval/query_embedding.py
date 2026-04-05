# retrieval/query_embedding.py
"""
Convert a user query string into a dense embedding vector.
"""

import numpy as np
from embeddings.embedding_model import generate_embedding


def embed_query(query: str) -> np.ndarray:
    """
    Encode *query* using the same model used for document chunks.

    Parameters
    ----------
    query : natural language question from the user

    Returns
    -------
    np.ndarray of shape (embedding_dim,), dtype float32, L2-normalised
    """
    if not query or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    return generate_embedding(query.strip())
