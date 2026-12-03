# Human Evaluation Rubric & Guidelines

Automated metrics such as Precision@K, MRR, and ROUGE capture surface overlap and ranking behavior, but cannot reliably verify factual grounding, subtle hallucinations, or citation precision. Use this rubric for structured human evaluation of generated summaries.

## Scoring Scale (1 to 5 per Criterion)

| Criterion | 1 (Poor) | 3 (Acceptable) | 5 (Excellent) |
|---|---|---|---|
| **Factual Accuracy & Grounding** | Contains fabricated claims or contradicts source chunks | Mostly accurate; minor imprecision without major fabrication | 100% grounded in retrieved excerpts; zero hallucinations; cites `[N]` accurately |
| **Relevance** | Misses the user query or summarizes off-topic chunks | Partially answers the query with some tangential content | Directly and completely addresses the user's question |
| **Completeness** | Omits critical facts present in the retrieved context | Captures main idea but misses important supporting points | Covers all salient retrieved points appropriate to the selected summary length |
| **Readability & Structure** | Disjointed, repetitive, or unclear prose | Clear and understandable, minor flow issues | Concise, coherent, well-formatted, and matches Short/Medium/Detailed expectations |

## Evaluation Worksheet Template

| Query ID | Query | Strategy | Summary Length | Factual Accuracy (1-5) | Relevance (1-5) | Completeness (1-5) | Readability (1-5) | Hallucination Observed? (Y/N) | Reviewer Notes |
|---|---|---|---|---|---|---|---|---|---|
| Q01 | | Hybrid | Medium | | | | | | |
| Q02 | | Hybrid | Medium | | | | | | |
| Q03 | | Hybrid | Detailed | | | | | | |

## Limitations of Automated Evaluation
1. **ROUGE Limitations:** ROUGE measures lexical n-gram overlap against a single reference summary (such as a paper abstract). A factually accurate, well-cited RAG summary phrased differently from the reference receives a lower ROUGE score, while a text with high word overlap but factual distortion can score well.
2. **Corpus-Bound Ground Truth:** Retrieval metrics depend on the completeness of relevance judgments (`expected_documents`). Other documents in the corpus may contain valid supplementary context not listed in the test set.
