# ranking/version_ranker.py
"""
Version-aware re-ranking of retrieved document chunks.

Final score formula
-------------------
final_score = 0.6 * semantic_similarity
            + 0.3 * recency_score
            + 0.1 * status_boost

Where:
  recency_score  ∈ [0, 1] — normalised by the most recent publication date
  status_boost   = +0.1 if active, -0.1 if deprecated
"""

from __future__ import annotations
from typing import List, Tuple, Dict, Any
from datetime import datetime

from utils.helpers import parse_date, normalise_score
from utils.config import (
    WEIGHT_SIMILARITY, WEIGHT_RECENCY, WEIGHT_STATUS,
    STATUS_BOOST_ACTIVE, STATUS_BOOST_DEPRECATED,
)


def compute_recency_score(
    dates: List[datetime],
) -> List[float]:
    """
    Map a list of publication datetimes to normalised recency scores ∈ [0, 1].
    The most recent document gets score 1.0, the oldest gets 0.0.
    """
    timestamps = [d.timestamp() for d in dates]
    return normalise_score(timestamps)


def compute_status_boost(status: str) -> float:
    """Return the status bonus/penalty for a single document chunk."""
    return STATUS_BOOST_ACTIVE if status.lower() == "active" else STATUS_BOOST_DEPRECATED


def rank_results(
    retrieved: List[Tuple[Dict[str, Any], float]],
) -> List[Dict[str, Any]]:
    """
    Re-rank a list of (metadata_dict, similarity_score) tuples and return
    enriched metadata dicts sorted by *final_score* descending.

    Parameters
    ----------
    retrieved : output of ``retrieve_for_query`` or ``search_vectors``

    Returns
    -------
    List of dicts, each containing original metadata fields plus:
      - ``similarity_score``  (raw cosine similarity)
      - ``recency_score``     (normalised)
      - ``status_boost``
      - ``final_score``
    Sorted highest → lowest by ``final_score``.
    """
    if not retrieved:
        return []

    # Parse dates once
    dates = [parse_date(meta.get("publication_date", "")) for meta, _ in retrieved]
    recency_scores = compute_recency_score(dates)

    ranked = []
    for (meta, sim_score), rec_score in zip(retrieved, recency_scores):
        boost = compute_status_boost(meta.get("status", "active"))
        final = (
            WEIGHT_SIMILARITY * float(sim_score)
            + WEIGHT_RECENCY   * rec_score
            + WEIGHT_STATUS    * boost
        )
        ranked.append({
            **meta,
            "similarity_score": round(float(sim_score), 4),
            "recency_score":    round(rec_score, 4),
            "status_boost":     boost,
            "final_score":      round(final, 4),
        })

    ranked.sort(key=lambda x: x["final_score"], reverse=True)
    return ranked
