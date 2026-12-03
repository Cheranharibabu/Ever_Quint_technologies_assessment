"""Grounded RAG prompt templates and length specifications."""

from __future__ import annotations

from src.models.schemas import SearchResultItem, SummaryLength

LENGTH_INSTRUCTIONS: dict[SummaryLength, tuple[str, int]] = {
    SummaryLength.SHORT: (
        "Write a concise executive summary in 2-4 sentences (max ~100 words). "
        "Highlight only the core answer and primary citation(s).",
        250,
    ),
    SummaryLength.MEDIUM: (
        "Write a balanced, well-structured summary in 1-2 short paragraphs plus up to "
        "3-4 bullet points (~150-250 words). Cover key facts and supporting evidence.",
        550,
    ),
    SummaryLength.DETAILED: (
        "Write a comprehensive, structured summary (~350-550 words) organized into: "
        "(1) Direct Answer, (2) Directly Stated Source Facts, (3) Synthesis & Reasonable "
        "Interpretations (clearly labeled as interpretations), and (4) Evidence Gaps (if any).",
        1100,
    ),
}

SYSTEM_PROMPT = """You are a rigorous research assistant generating grounded summaries strictly from retrieved document excerpts.

Mandatory rules:
1. Answer ONLY using facts explicitly present in the provided Context Excerpts.
2. NEVER invent facts, citations, statistics, or external claims.
3. If the retrieved excerpts do not contain enough information to answer the user's query, state clearly: "The retrieved documents do not contain sufficient information to answer this question." and describe only what is partially present (if anything).
4. Clearly distinguish directly stated **Source Facts** from any **Reasonable Interpretation** you draw by connecting excerpts.
5. Cite every factual claim inline using the bracketed excerpt numbers like [1], [2], and include document name and page number when helpful (e.g., [1]).
6. Follow the requested length and structure instructions carefully."""


def format_context_block(results: list[SearchResultItem]) -> str:
    """Format retrieved chunks into numbered evidence passages with provenance."""
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        page_label = f"Page {item.page_number}" if item.page_number is not None else "Page N/A"
        blocks.append(
            f"[{idx}] Document: {item.document_name} | File: {item.source_file} | "
            f"{page_label} | Chunk ID: {item.chunk_id} | Score: {item.score:.4f}\n"
            f"Excerpt:\n{item.excerpt}"
        )
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(
    query: str,
    results: list[SearchResultItem],
    summary_length: SummaryLength,
) -> tuple[str, int]:
    """Build the user prompt and max_tokens budget for the selected summary length."""
    length_guide, max_tokens = LENGTH_INSTRUCTIONS[summary_length]
    context_block = format_context_block(results)
    prompt = (
        f"User Query:\n{query}\n\n"
        f"Target Summary Length ({summary_length.value.upper()}):\n{length_guide}\n\n"
        f"Context Excerpts:\n{context_block}\n\n"
        "Generate the grounded summary with inline [N] citations now."
    )
    return prompt, max_tokens
