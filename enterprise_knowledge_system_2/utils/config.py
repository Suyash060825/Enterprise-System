# utils/config.py
"""
Central configuration for the Enterprise Knowledge Intelligence System.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "documents")
INDEX_PATH = os.path.join(BASE_DIR, "data", "faiss.index")
METADATA_PATH = os.path.join(BASE_DIR, "data", "metadata.json")

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE = 500          # words per chunk
CHUNK_OVERLAP = 50        # overlapping words between consecutive chunks

# ── Embedding ─────────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ── Retrieval ─────────────────────────────────────────────────────────────
TOP_K = 5                 # number of chunks to retrieve from FAISS

# ── Ranking weights ───────────────────────────────────────────────────────
WEIGHT_SIMILARITY = 0.6
WEIGHT_RECENCY    = 0.3
WEIGHT_STATUS     = 0.1
STATUS_BOOST_ACTIVE     =  0.1
STATUS_BOOST_DEPRECATED = -0.1

# ── LLM ───────────────────────────────────────────────────────────────────
# Uses Anthropic Claude via the claude.ai artifact API (no key needed in UI).
# Set ANTHROPIC_API_KEY in environment when running locally.
LLM_MODEL = "claude-sonnet-4-20250514"
LLM_MAX_TOKENS = 1024
