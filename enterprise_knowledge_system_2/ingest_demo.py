#!/usr/bin/env python3
"""
ingest_demo.py
--------------
Run this script once to index the sample documents bundled with the project.

Usage:
    cd enterprise_knowledge_system
    python ingest_demo.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ingestion.extract_text import extract_txt_text
from ingestion.chunking import chunk_text
from ingestion.metadata import build_chunks_with_metadata
from embeddings.generate_embeddings import embed_documents
from vector_store.vector_manager import VectorManager

DEMO_DOCUMENTS = [
    {
        "path": "data/documents/hr_medical_policy_v3.2.txt",
        "document_name":    "HR Medical Policy",
        "version_number":   "3.2",
        "publication_date": "2024-06-01",
        "status":           "active",
        "section":          "Reimbursement Eligibility",
    },
    {
        "path": "data/documents/hr_medical_policy_v2.0_deprecated.txt",
        "document_name":    "HR Medical Policy",
        "version_number":   "2.0",
        "publication_date": "2021-01-15",
        "status":           "deprecated",
        "section":          "Reimbursement Eligibility",
    },
]


def main():
    all_chunks = []

    for doc in DEMO_DOCUMENTS:
        print(f"\n── Processing: {doc['path']}")
        text = extract_txt_text(doc["path"])
        chunks = chunk_text(text)
        doc_info = {k: v for k, v in doc.items() if k != "path"}
        tagged = build_chunks_with_metadata(chunks, doc_info)
        all_chunks.extend(tagged)
        print(f"   {len(chunks)} chunks created")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("Generating embeddings…")
    embeddings, meta = embed_documents(all_chunks)

    vm = VectorManager()
    vm.store_embeddings(embeddings, meta)
    print("\n✅ Knowledge base ready. Run: streamlit run app/main.py")


if __name__ == "__main__":
    main()
