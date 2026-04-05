# evaluation/metrics.py
"""
Retrieval evaluation metrics:
  - Precision@K
  - Recall@K
  - Outdated Retrieval Rate
"""

from typing import List, Dict, Any


def compute_precision(
    retrieved: List[Dict[str, Any]],
    relevant_ids: List[str],
    k: int = 5,
) -> float:
    """
    Precision@K: fraction of top-K retrieved chunks that are relevant.

    Parameters
    ----------
    retrieved    : ranked list of chunk dicts (must contain ``chunk_id``)
    relevant_ids : ground-truth set of relevant chunk ids
    k            : cutoff

    Returns
    -------
    float ∈ [0, 1]
    """
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for c in top_k if c.get("chunk_id") in relevant_ids)
    return hits / len(top_k)


def compute_recall(
    retrieved: List[Dict[str, Any]],
    relevant_ids: List[str],
    k: int = 5,
) -> float:
    """
    Recall@K: fraction of all relevant chunks found in the top-K.

    Parameters
    ----------
    retrieved    : ranked list of chunk dicts
    relevant_ids : ground-truth set of relevant chunk ids
    k            : cutoff

    Returns
    -------
    float ∈ [0, 1]
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for c in top_k if c.get("chunk_id") in relevant_ids)
    return hits / len(relevant_ids)


def compute_outdated_retrieval_rate(
    retrieved: List[Dict[str, Any]],
    k: int = 5,
) -> float:
    """
    Outdated Retrieval Rate: fraction of top-K chunks that are deprecated.

    Parameters
    ----------
    retrieved : ranked list of chunk dicts (must contain ``status``)
    k         : cutoff

    Returns
    -------
    float ∈ [0, 1]
    """
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    deprecated = sum(
        1 for c in top_k if c.get("status", "active").lower() == "deprecated"
    )
    return deprecated / len(top_k)


def evaluate(
    retrieved: List[Dict[str, Any]],
    relevant_ids: List[str],
    k: int = 5,
) -> Dict[str, float]:
    """
    Compute all metrics and return a summary dict.
    """
    return {
        f"Precision@{k}": round(compute_precision(retrieved, relevant_ids, k), 4),
        f"Recall@{k}":    round(compute_recall(retrieved, relevant_ids, k), 4),
        "Outdated_Retrieval_Rate": round(
            compute_outdated_retrieval_rate(retrieved, k), 4
        ),
    }
