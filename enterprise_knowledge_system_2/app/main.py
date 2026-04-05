# app/main.py
"""
Enterprise Knowledge Intelligence System — Streamlit Interface.

Run with:
    streamlit run app/main.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import streamlit as st
import anthropic

# ── Pipeline imports ──────────────────────────────────────────────────────
from ingestion.extract_text import load_documents
from ingestion.chunking import chunk_text
from ingestion.metadata import build_chunks_with_metadata
from embeddings.generate_embeddings import embed_documents
from vector_store.vector_manager import VectorManager
from retrieval.semantic_search import retrieve_for_query
from ranking.version_ranker import rank_results
from generation.prompt_builder import build_prompt
from utils.config import DATA_DIR, TOP_K, LLM_MODEL, LLM_MAX_TOKENS

# ─────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise Knowledge Intelligence System",
    page_icon="🏢",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────────────
if "vm" not in st.session_state:
    st.session_state.vm = VectorManager()
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "doc_registry" not in st.session_state:
    st.session_state.doc_registry: list = []

# ─────────────────────────────────────────────────────────────────────────
# Helper — generate answer via Anthropic API
# ─────────────────────────────────────────────────────────────────────────

def call_llm(prompt: dict) -> str:
    """Call Anthropic Claude and return the answer text."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    msg = client.messages.create(
        model=LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        system=prompt["system"],
        messages=[{"role": "user", "content": prompt["user"]}],
    )
    return msg.content[0].text.strip()


# ─────────────────────────────────────────────────────────────────────────
# Sidebar — Document Management
# ─────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/knowledge-sharing.png", width=60)
    st.title("📁 Document Management")
    st.divider()

    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF / DOCX / TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    st.subheader("Document Metadata")
    doc_name    = st.text_input("Document Name", "HR Policy")
    version     = st.text_input("Version", "1.0")
    pub_date    = st.date_input("Publication Date")
    status      = st.selectbox("Status", ["active", "deprecated"])
    section     = st.text_input("Section", "General")

    build_btn = st.button("⚙️ Build Knowledge Base", type="primary", use_container_width=True)

    st.divider()
    st.caption("Registered documents:")
    for entry in st.session_state.doc_registry:
        icon = "✅" if entry["status"] == "active" else "⛔"
        st.caption(f"{icon} {entry['document_name']} v{entry['version_number']}")

# ─────────────────────────────────────────────────────────────────────────
# Build knowledge base
# ─────────────────────────────────────────────────────────────────────────
if build_btn and uploaded_files:
    os.makedirs(DATA_DIR, exist_ok=True)
    all_chunks = []

    progress = st.sidebar.progress(0, text="Processing documents…")
    n = len(uploaded_files)

    for i, uf in enumerate(uploaded_files):
        # Save to disk so extract_text functions can read it
        save_path = os.path.join(DATA_DIR, uf.name)
        with open(save_path, "wb") as f:
            f.write(uf.read())

        # Re-extract via the pipeline
        ext = os.path.splitext(uf.name)[1].lower()
        if ext == ".pdf":
            from ingestion.extract_text import extract_pdf_text
            text = extract_pdf_text(save_path)
        elif ext == ".docx":
            from ingestion.extract_text import extract_docx_text
            text = extract_docx_text(save_path)
        else:
            from ingestion.extract_text import extract_txt_text
            text = extract_txt_text(save_path)

        chunks = chunk_text(text)
        doc_info = {
            "document_name":    doc_name or uf.name,
            "version_number":   version,
            "publication_date": str(pub_date),
            "status":           status,
            "section":          section,
        }
        tagged = build_chunks_with_metadata(chunks, doc_info)
        all_chunks.extend(tagged)

        # Track in registry
        st.session_state.doc_registry.append(doc_info)
        progress.progress((i + 1) / n, text=f"Processed: {uf.name}")

    if all_chunks:
        with st.spinner("Generating embeddings and indexing…"):
            embeddings, meta = embed_documents(all_chunks, show_progress=False)
            st.session_state.vm.store_embeddings(embeddings, meta)
            st.session_state.indexed = True

        st.sidebar.success(f"✅ Indexed {len(all_chunks)} chunks from {n} document(s).")
    else:
        st.sidebar.error("No text extracted from uploaded documents.")

# ─────────────────────────────────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────────────────────────────────
st.title("🏢 Enterprise Knowledge Intelligence System")
st.markdown(
    "Version-Aware Retrieval-Augmented Generation for Enterprise Document Retrieval"
)
st.divider()

# ── Try loading existing index ────────────────────────────────────────────
if not st.session_state.indexed:
    try:
        st.session_state.vm.load()
        st.session_state.indexed = True
        st.info("ℹ️ Loaded existing knowledge base from disk.", icon="📂")
    except FileNotFoundError:
        st.warning(
            "No knowledge base found. Upload documents in the sidebar and click "
            "**Build Knowledge Base** to get started.",
            icon="⚠️",
        )

# ── Query interface ───────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_input(
        "💬 Ask a question about your enterprise documents",
        placeholder="e.g. Am I eligible for medical reimbursement?",
    )
with col2:
    top_k_sel = st.number_input("Top-K results", min_value=1, max_value=20, value=TOP_K)

submit = st.button("🔍 Search & Answer", type="primary", disabled=not st.session_state.indexed)

# ─────────────────────────────────────────────────────────────────────────
# Pipeline execution
# ─────────────────────────────────────────────────────────────────────────
if submit and query.strip():

    with st.spinner("Retrieving relevant chunks…"):
        raw_results = retrieve_for_query(query, st.session_state.vm, k=int(top_k_sel))

    with st.spinner("Applying version-aware ranking…"):
        ranked = rank_results(raw_results)

    with st.spinner("Generating answer…"):
        prompt = build_prompt(ranked, query)
        try:
            answer_text = call_llm(prompt)
        except Exception as e:
            answer_text = f"[LLM error — check your API key] {e}"

    # ── Answer display ────────────────────────────────────────────────────
    st.subheader("📝 Answer")
    st.success(answer_text)

    # ── Citations ─────────────────────────────────────────────────────────
    st.subheader("📚 Sources")
    seen_keys = set()
    for chunk in ranked:
        key = (chunk.get("document_name"), chunk.get("version_number"), chunk.get("section"))
        if key in seen_keys:
            continue
        seen_keys.add(key)

        status_icon = "✅" if chunk.get("status") == "active" else "⛔"
        with st.expander(
            f"{status_icon} {chunk.get('document_name')} — "
            f"v{chunk.get('version_number')} | {chunk.get('section')} "
            f"(score: {chunk.get('final_score', 0):.3f})"
        ):
            st.markdown(f"**Document:** {chunk.get('document_name')}")
            st.markdown(f"**Version:** {chunk.get('version_number')}")
            st.markdown(f"**Section:** {chunk.get('section')}")
            st.markdown(f"**Status:** {chunk.get('status')}")
            st.markdown(f"**Published:** {chunk.get('publication_date')}")
            st.divider()
            st.markdown("**Excerpt:**")
            st.caption(chunk.get("text", "")[:400] + "…")
            st.divider()
            cols = st.columns(3)
            cols[0].metric("Similarity", f"{chunk.get('similarity_score', 0):.3f}")
            cols[1].metric("Recency",    f"{chunk.get('recency_score', 0):.3f}")
            cols[2].metric("Final Score",f"{chunk.get('final_score', 0):.3f}")

    # ── Debug: ranking table ──────────────────────────────────────────────
    with st.expander("🔬 Ranking Details (all retrieved chunks)"):
        import pandas as pd
        df = pd.DataFrame([
            {
                "Document":   c.get("document_name"),
                "Version":    c.get("version_number"),
                "Status":     c.get("status"),
                "Similarity": c.get("similarity_score"),
                "Recency":    c.get("recency_score"),
                "Boost":      c.get("status_boost"),
                "Final":      c.get("final_score"),
            }
            for c in ranked
        ])
        st.dataframe(df, use_container_width=True)

elif submit and not query.strip():
    st.warning("Please enter a question before submitting.")

# ─────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Enterprise Knowledge Intelligence System — "
    "Version-Aware RAG Pipeline | Powered by Sentence-Transformers + FAISS + Claude"
)
