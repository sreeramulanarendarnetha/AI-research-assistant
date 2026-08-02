"""
Retrieval-Augmented Generation question answering with explicit source
citations (document + page number) and session-based conversation memory.
"""
from typing import Optional, List, Dict, Any

from langchain_core.prompts import PromptTemplate

from config.settings import settings
from src.vector_store.manager import VectorStoreManager
from src.rag.llm_client import get_llm

FALLBACK_MESSAGE = "I cannot determine the answer from the provided documents."

PROMPT_TEMPLATE = """You are an AI Research Assistant. Answer the user's question using ONLY \
the provided document context below. Do not use outside knowledge. If the \
context does not contain sufficient information to answer, respond exactly with: \
"{fallback}"

Conversation History:
{history}

Context:
{context}

Question: {question}

Provide a clear, direct answer, then an explicit "Sources:" list with document \
names and page numbers used.
"""


class RAGQuestionAnswering:
    def __init__(self, vector_store: Optional[VectorStoreManager] = None):
        self.vector_store = vector_store or VectorStoreManager()
        self.llm = get_llm(temperature=0.0)
        self.prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["history", "context", "question", "fallback"],
        )

    @staticmethod
    def _build_context(hits: List[Dict[str, Any]]) -> str:
        context_str = ""
        for h in hits:
            meta = h["metadata"]
            context_str += (
                f"\n--- Source: {meta.get('file_name', 'Unknown')} "
                f"(Page {meta.get('page_number', 'N/A')}) ---\n{h['text']}\n"
            )
        return context_str

    @staticmethod
    def _format_history(messages: List[Dict[str, str]]) -> str:
        if not messages:
            return "(no prior conversation)"
        lines = []
        for m in messages[-6:]:  # keep last 6 turns for context window efficiency
            role = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{role}: {m['content']}")
        return "\n".join(lines)

    def answer_question(
        self,
        query: str,
        history_messages: Optional[List[Dict[str, str]]] = None,
        doc_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        k = top_k or settings.top_k
        hits = self.vector_store.hybrid_search(query, k=k, doc_ids=doc_ids)

        if not hits:
            return {"answer": FALLBACK_MESSAGE, "citations": [], "retrieved_context": []}

        context_str = self._build_context(hits)
        history_str = self._format_history(history_messages or [])

        formatted_prompt = self.prompt.format(
            history=history_str,
            context=context_str,
            question=query,
            fallback=FALLBACK_MESSAGE,
        )

        response = self.llm.invoke(formatted_prompt)

        citations = [
            {"document": h["metadata"].get("file_name"), "page": h["metadata"].get("page_number")}
            for h in hits
        ]

        return {
            "answer": response.content,
            "citations": citations,
            "retrieved_context": [h["text"] for h in hits],
        }
