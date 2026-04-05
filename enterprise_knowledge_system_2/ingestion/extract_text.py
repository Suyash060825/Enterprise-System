# ingestion/extract_text.py
"""
Document text extraction for PDF, DOCX, and TXT files.
"""

import os
from pathlib import Path
from typing import Dict

from utils.helpers import clean_text


def extract_pdf_text(file_path: str) -> str:
    """Extract and return plain text from a PDF file."""
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return clean_text("\n".join(pages))


def extract_docx_text(file_path: str) -> str:
    """Extract and return plain text from a DOCX file."""
    from docx import Document
    doc = Document(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return clean_text("\n".join(paragraphs))


def extract_txt_text(file_path: str) -> str:
    """Read and return text from a plain-text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return clean_text(f.read())


def load_documents(directory: str) -> Dict[str, str]:
    """
    Walk *directory* and return a mapping of
    ``{filename: extracted_text}`` for every supported file.

    Supported extensions: .pdf, .docx, .txt
    """
    extractors = {
        ".pdf":  extract_pdf_text,
        ".docx": extract_docx_text,
        ".txt":  extract_txt_text,
    }

    documents: Dict[str, str] = {}
    for fp in Path(directory).iterdir():
        ext = fp.suffix.lower()
        if ext in extractors:
            try:
                text = extractors[ext](str(fp))
                if text:
                    documents[fp.name] = text
                    print(f"[ingestion] loaded: {fp.name}  ({len(text)} chars)")
            except Exception as exc:
                print(f"[ingestion] ERROR reading {fp.name}: {exc}")
    return documents
