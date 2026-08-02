"""
Multi-tier document summarization: Executive Summary, Technical Summary,
Bullet Point Breakdown, and Key Takeaways — generated strictly from the
document's indexed chunks.
"""
from typing import Optional

from langchain_core.prompts import PromptTemplate

from src.vector_store.manager import VectorStoreManager
from src.rag.llm_client import get_llm

SUMMARY_PROMPT = """You are an AI Research Assistant. Using ONLY the document content below, \
produce a structured summary with these exact sections:

## Executive Summary
(2-3 sentences, high level, for a non-technical audience)

## Technical Summary
(A detailed paragraph covering methodology, findings, and technical depth)

## Bullet Point Breakdown
(5-8 concise bullet points of the most important content)

## Key Takeaways
(3-5 bullet points on why this document matters / practical implications)

Do not invent information not present in the content below.

Document Content:
{content}
"""


class DocumentSummarizer:
    def __init__(self, vector_store: Optional[VectorStoreManager] = None):
        self.vector_store = vector_store or VectorStoreManager()
        self.llm = get_llm(temperature=0.1)
        self.prompt = PromptTemplate(template=SUMMARY_PROMPT, input_variables=["content"])

    def summarize_document(self, doc_id: str, max_chars: int = 12000) -> str:
        chunks = self.vector_store.get_chunks_for_document(doc_id)
        if not chunks:
            return "No indexed content found for this document."

        # Sort by page number for a coherent reading order, then trim to fit
        # a reasonable context budget.
        chunks_sorted = sorted(chunks, key=lambda c: c["metadata"].get("page_number", 0))
        full_text = "\n".join(c["text"] for c in chunks_sorted)
        content = full_text[:max_chars]

        formatted_prompt = self.prompt.format(content=content)
        response = self.llm.invoke(formatted_prompt)
        return response.content
