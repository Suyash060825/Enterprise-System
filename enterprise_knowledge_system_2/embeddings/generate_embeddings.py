# embeddings/generate_embeddings.py
"""
Batch-encode document chunks and return embedding matrix + metadata list.
"""

from typing import List, Dict, Any, Tuple
import numpy as np

from embeddings.embedding_model import load_embedding_model


def embed_documents(
    chunks: List[Dict[str, Any]],
    batch_size: int = 64,
    show_progress: bool = True,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Convert a list of metadata-enriched chunk dicts into dense embeddings.

    Parameters
    ----------
    chunks        : output of ``build_chunks_with_metadata``
    batch_size    : encoding batch size
    show_progress : print progress to stdout

    Returns
    -------
    embeddings : np.ndarray of shape (n_chunks, embedding_dim)
    metadata   : same list of dicts (unchanged, returned for convenience)
    """
    model = load_embedding_model()
    texts = [c["text"] for c in chunks]

    if show_progress:
        print(f"[embeddings] encoding {len(texts)} chunks …")

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )

    embeddings = vectors.astype(np.float32)

    if show_progress:
        print(f"[embeddings] done — shape: {embeddings.shape}")

    return embeddings, chunks
