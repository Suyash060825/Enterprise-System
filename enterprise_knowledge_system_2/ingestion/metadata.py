# ingestion/metadata.py
"""
Attach document lifecycle metadata to each text chunk.
"""

from typing import Dict, Any, List


# ── Default document info schema ──────────────────────────────────────────
DEFAULT_DOC_INFO: Dict[str, Any] = {
    "document_name":    "Unknown",
    "version_number":   "1.0",
    "publication_date": "2020-01-01",
    "status":           "active",   # "active" | "deprecated"
    "section":          "General",
}


def attach_metadata(
    chunk: str,
    document_info: Dict[str, Any],
    chunk_index: int = 0,
) -> Dict[str, Any]:
    """
    Combine a text chunk with its document metadata.

    Parameters
    ----------
    chunk         : the chunk text string
    document_info : dict with keys matching DEFAULT_DOC_INFO
    chunk_index   : positional index of the chunk within the document

    Returns
    -------
    Dict containing ``text`` plus all metadata fields.
    """
    merged = {**DEFAULT_DOC_INFO, **document_info}
    return {
        "text":             chunk,
        "chunk_index":      chunk_index,
        "document_name":    merged["document_name"],
        "version_number":   str(merged["version_number"]),
        "publication_date": str(merged["publication_date"]),
        "status":           merged["status"].lower(),
        "section":          merged["section"],
    }


def build_chunks_with_metadata(
    chunks: List[str],
    document_info: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Apply ``attach_metadata`` to every chunk in *chunks*.

    Returns
    -------
    List of metadata-enriched chunk dicts.
    """
    return [
        attach_metadata(chunk, document_info, idx)
        for idx, chunk in enumerate(chunks)
    ]
