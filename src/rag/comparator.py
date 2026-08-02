"""
Multi-document comparison engine: analyzes methodologies, advantages /
disadvantages, similarities, and implementation approaches across a set of
selected documents.
"""
from typing import List, Optional

from langchain_core.prompts import PromptTemplate

from src.vector_store.manager import VectorStoreManager
from src.rag.llm_client import get_llm

COMPARISON_PROMPT = """You are an AI Research Assistant. Compare the following documents using \
ONLY the content provided. Structure your response with these sections:

## Methodologies
(How does each document approach its subject matter?)

## Advantages / Disadvantages
(Trade-offs identified in each document's approach)

## Similarities
(Common themes, techniques, or conclusions across documents)

## Implementation Approaches
(Concrete technical or practical approaches described)

Do not fabricate information not present in the content below.

{documents_block}
"""


class DocumentComparator:
    def __init__(self, vector_store: Optional[VectorStoreManager] = None):
        self.vector_store = vector_store or VectorStoreManager()
        self.llm = get_llm(temperature=0.1)
        self.prompt = PromptTemplate(template=COMPARISON_PROMPT, input_variables=["documents_block"])

    def compare_documents(self, doc_ids: List[str], file_names: Optional[dict] = None,
                           max_chars_per_doc: int = 6000) -> str:
        if len(doc_ids) < 2:
            raise ValueError("At least two doc_ids are required for comparison.")

        documents_block = ""
        for doc_id in doc_ids:
            chunks = self.vector_store.get_chunks_for_document(doc_id)
            if not chunks:
                continue
            chunks_sorted = sorted(chunks, key=lambda c: c["metadata"].get("page_number", 0))
            text = "\n".join(c["text"] for c in chunks_sorted)[:max_chars_per_doc]
            name = (file_names or {}).get(doc_id, doc_id)
            documents_block += f"\n=== Document: {name} (doc_id: {doc_id}) ===\n{text}\n"

        if not documents_block:
            return "No indexed content found for the selected documents."

        formatted_prompt = self.prompt.format(documents_block=documents_block)
        response = self.llm.invoke(formatted_prompt)
        return response.content
