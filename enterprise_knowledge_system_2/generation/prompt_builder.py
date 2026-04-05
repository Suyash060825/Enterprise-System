# generation/prompt_builder.py
"""
Construct the LLM prompt from ranked context chunks and the user query.
"""

from typing import List, Dict, Any


_SYSTEM_PROMPT = """\
You are an enterprise knowledge assistant. Answer the user's question using ONLY
the document context provided below. Do not use any external knowledge.

If the context does not contain enough information to answer, say:
"I could not find a definitive answer in the available documents."

Always be concise, accurate, and professional.\
"""

_CONTEXT_TEMPLATE = """\
--- Document: {document_name} | Version: {version_number} | \
Section: {section} | Status: {status} ---
{text}
"""


def build_prompt(
    context_chunks: List[Dict[str, Any]],
    query: str,
) -> Dict[str, str]:
    """
    Assemble the system and user messages for the LLM call.

    Parameters
    ----------
    context_chunks : ranked list of chunk dicts (output of ``rank_results``)
    query          : original user question

    Returns
    -------
    dict with keys ``system`` and ``user``.
    """
    context_blocks = [
        _CONTEXT_TEMPLATE.format(
            document_name=c.get("document_name", "Unknown"),
            version_number=c.get("version_number", "N/A"),
            section=c.get("section", "N/A"),
            status=c.get("status", "N/A"),
            text=c.get("text", "").strip(),
        )
        for c in context_chunks
    ]

    context_str = "\n\n".join(context_blocks)

    user_message = (
        f"Context:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

    return {"system": _SYSTEM_PROMPT, "user": user_message}
