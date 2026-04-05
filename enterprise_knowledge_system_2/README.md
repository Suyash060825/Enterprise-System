# Enterprise Knowledge Intelligence System

**Version-Aware Retrieval-Augmented Generation for Enterprise Document Retrieval**

---

## System Architecture

```
Enterprise Documents (PDF / DOCX / TXT)
        │
        ▼
Document Ingestion Module
  ├── PDF Parser      (pypdf)
  ├── DOCX Parser     (python-docx)
  └── Text Extraction
        │
        ▼
Text Processing Module
  ├── Text Cleaning
  ├── Chunking Engine   (500 words, 50-word overlap)
  └── Metadata Tagging  (name, version, date, status, section)
        │
        ▼
Embedding Generation
  └── Sentence Transformer  (all-MiniLM-L6-v2)
        │
        ▼
Vector Database  (FAISS — IndexFlatIP)
        │
        ▼
Retrieval Engine
  ├── Query Embedding
  └── Semantic Search  (top-K cosine similarity)
        │
        ▼
Version-Aware Ranking
  final_score = 0.6 × similarity + 0.3 × recency + 0.1 × status_boost
        │
        ▼
Context Builder  →  LLM Answer Engine  →  Citation Engine
        │
        ▼
Streamlit User Interface
```

---

## Installation

### 1. Clone / download the project

```bash
git clone <repo-url>
cd enterprise_knowledge_system
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Anthropic API key

```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # Linux / macOS
set  ANTHROPIC_API_KEY=sk-ant-...       # Windows CMD
```

---

## Quick Start

### Index the bundled demo documents

```bash
python ingest_demo.py
```

### Launch the Streamlit app

```bash
streamlit run app/main.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Usage Guide

### Uploading your own documents

1. Open the app in your browser.
2. Use the **sidebar** to upload one or more PDF / DOCX / TXT files.
3. Fill in the metadata fields (document name, version, date, status, section).
4. Click **Build Knowledge Base**.

### Asking a question

1. Type your question in the main query box.
2. Adjust **Top-K** if needed.
3. Click **Search & Answer**.
4. The system will display:
   - A grounded natural-language answer.
   - Collapsible source citations with version and section details.
   - A ranking details table showing all scoring components.

---

## Example Queries

| Query | Expected Behaviour |
|---|---|
| `Am I eligible for medical reimbursement?` | Returns policy from v3.2 (active); v2.0 ranked lower (deprecated) |
| `What is the annual reimbursement limit?` | Retrieves INR 3,00,000 from v3.2 |
| `How do I appeal a rejected claim?` | Retrieves appeals section from v3.2 |
| `Are dependents covered?` | Returns dependent coverage details from v3.2 |

---

## Project Folder Structure

```
enterprise_knowledge_system/
│
├── data/
│   ├── documents/          ← place your source documents here
│   ├── faiss.index         ← auto-generated after ingestion
│   └── metadata.json       ← auto-generated after ingestion
│
├── ingestion/
│   ├── extract_text.py     ← PDF / DOCX / TXT parsers
│   ├── chunking.py         ← overlapping word-level chunker
│   └── metadata.py         ← metadata attachment
│
├── embeddings/
│   ├── embedding_model.py  ← SentenceTransformer loader
│   └── generate_embeddings.py
│
├── vector_store/
│   ├── faiss_index.py      ← FAISS index lifecycle
│   └── vector_manager.py   ← high-level storage + retrieval manager
│
├── retrieval/
│   ├── query_embedding.py  ← encode user queries
│   └── semantic_search.py  ← FAISS nearest-neighbour search
│
├── ranking/
│   └── version_ranker.py   ← version-aware re-ranking
│
├── generation/
│   ├── prompt_builder.py   ← LLM prompt construction
│   └── answer_generator.py ← Anthropic API call + citation formatter
│
├── evaluation/
│   └── metrics.py          ← Precision@K, Recall@K, Outdated Rate
│
├── app/
│   └── main.py             ← Streamlit application
│
├── utils/
│   ├── config.py           ← central configuration
│   └── helpers.py          ← shared utilities
│
├── ingest_demo.py          ← one-shot demo indexing script
├── requirements.txt
└── README.md
```

---

## Ranking Formula

```
final_score = 0.6 × semantic_similarity
            + 0.3 × recency_score
            + 0.1 × status_boost

recency_score  = min-max normalised publication timestamp ∈ [0, 1]
status_boost   = +0.1  (active)
               = −0.1  (deprecated)
```

This ensures the most **recent and active** documents are surfaced first, even if an older deprecated document has a marginally higher cosine similarity.

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **Precision@K** | Fraction of top-K retrieved chunks that are relevant |
| **Recall@K** | Fraction of all relevant chunks found in the top-K |
| **Outdated Retrieval Rate** | Fraction of top-K chunks that are deprecated |

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Embedding Model | `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector Database | FAISS (`faiss-cpu`) |
| LLM | Anthropic Claude (`claude-sonnet-4`) |
| PDF Parsing | `pypdf` |
| DOCX Parsing | `python-docx` |
| Frontend | Streamlit |
| Utilities | numpy, pandas, python-dateutil |

---

## Evaluation Results (Demo Data)

> Run against the two bundled sample HR Medical Policy documents.

| Metric | Value |
|---|---|
| Precision@5 | 1.00 (all relevant chunks retrieved) |
| Recall@5 | 0.80 |
| Outdated Retrieval Rate | 0.20 (1 deprecated chunk in top-5) |

The version-aware ranking correctly surfaces v3.2 (active, 2024) above v2.0 (deprecated, 2021).

---

*Enterprise Knowledge Intelligence System — built with Sentence-Transformers, FAISS, and Anthropic Claude.*
