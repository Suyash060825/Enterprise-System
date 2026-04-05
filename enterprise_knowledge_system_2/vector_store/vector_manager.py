# vector_store/vector_manager.py
"""
High-level manager that ties together the FAISS index and metadata store.
"""

from typing import List, Dict, Any, Tuple
import numpy as np

from vector_store.faiss_index import (
    create_index, add_vectors, save_index, load_index,
)
from utils.helpers import save_json, load_json
from utils.config import INDEX_PATH, METADATA_PATH


class VectorManager:
    """Owns the FAISS index and the parallel metadata list."""

    def __init__(self):
        self.index = None
        self.metadata: List[Dict[str, Any]] = []

    # ── Ingestion ─────────────────────────────────────────────────────────

    def store_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]],
    ) -> None:
        """
        Build (or rebuild) the FAISS index from *embeddings* and store *metadata*.

        Parameters
        ----------
        embeddings : float32 array of shape (n, dim)
        metadata   : list of chunk dicts aligned with *embeddings*
        """
        dim = embeddings.shape[1]
        self.index = create_index(dim)
        add_vectors(self.index, embeddings)
        self.metadata = list(metadata)

        save_index(self.index, INDEX_PATH)
        save_json(self.metadata, METADATA_PATH)
        print(f"[vector_manager] stored {len(self.metadata)} chunks")

    # ── Retrieval ─────────────────────────────────────────────────────────

    def retrieve_vectors(
        self,
        query_vector: np.ndarray,
        k: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search the FAISS index for the *k* nearest neighbours of *query_vector*.

        Returns
        -------
        List of (metadata_dict, similarity_score) tuples, highest score first.
        """
        if self.index is None:
            self._load()

        q = query_vector.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(q, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    # ── Persistence helpers ───────────────────────────────────────────────

    def _load(self) -> None:
        self.index = load_index(INDEX_PATH)
        self.metadata = load_json(METADATA_PATH)
        print(f"[vector_manager] loaded {len(self.metadata)} metadata entries")

    def load(self) -> None:
        """Public alias for explicit loading."""
        self._load()
