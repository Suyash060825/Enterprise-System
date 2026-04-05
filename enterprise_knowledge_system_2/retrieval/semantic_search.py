# retrieval/semantic_search.py
"""
Semantic retrieval: embed query → FAISS nearest-neighbour search.
"""

from typing import List, Tuple, Dict, Any
import numpy as np

from retrieval.query_embedding import embed_query
from vector_store.vector_manager import VectorManager
from utils.config import TOP_K


def search_vectors(
    query_vector: np.ndarray,
    manager: VectorManager,
    k: int = TOP_K,
) -> List[Tuple[Dict[str, Any], float]]:
    """
    Retrieve the *k* most similar chunks for *query_vector*.

    Parameters
    ----------
    query_vector : encoded query (shape [dim,])
    manager      : initialised VectorManager instance
    k            : number of results to return

    Returns
    -------
    List of (metadata_dict, similarity_score) tuples.
    """
    return manager.retrieve_vectors(query_vector, k=k)


def retrieve_for_query(
    query: str,
    manager: VectorManager,
    k: int = TOP_K,
) -> List[Tuple[Dict[str, Any], float]]:
    """
    End-to-end helper: encode *query* then call ``search_vectors``.

    Returns
    -------
    List of (metadata_dict, raw_similarity_score) tuples.
    """
    query_vec = embed_query(query)
    return search_vectors(query_vec, manager, k=k)
