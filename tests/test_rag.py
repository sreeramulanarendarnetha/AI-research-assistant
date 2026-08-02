"""
Unit tests for the RAG QA chain's fallback behavior (no live LLM/vector
store required — the vector store search is mocked).
"""
from unittest.mock import MagicMock

from src.rag.qa_chain import RAGQuestionAnswering, FALLBACK_MESSAGE


def test_answer_question_returns_fallback_when_no_hits():
    mock_store = MagicMock()
    mock_store.hybrid_search.return_value = []

    qa = RAGQuestionAnswering.__new__(RAGQuestionAnswering)  # bypass __init__ (no LLM call)
    qa.vector_store = mock_store
    qa.llm = MagicMock()
    from langchain_core.prompts import PromptTemplate
    from src.rag.qa_chain import PROMPT_TEMPLATE
    qa.prompt = PromptTemplate(
        template=PROMPT_TEMPLATE, input_variables=["history", "context", "question", "fallback"]
    )

    result = qa.answer_question("What is the capital of nowhere?")

    assert result["answer"] == FALLBACK_MESSAGE
    assert result["citations"] == []
    assert result["retrieved_context"] == []


def test_answer_question_builds_citations_from_hits():
    mock_store = MagicMock()
    mock_store.hybrid_search.return_value = [
        {
            "chunk_id": "doc1_c0",
            "text": "Sample retrieved text.",
            "metadata": {"file_name": "paper.pdf", "page_number": 3, "doc_id": "doc1"},
        }
    ]

    qa = RAGQuestionAnswering.__new__(RAGQuestionAnswering)
    qa.vector_store = mock_store
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="This is the answer.")
    qa.llm = mock_llm
    from langchain_core.prompts import PromptTemplate
    from src.rag.qa_chain import PROMPT_TEMPLATE
    qa.prompt = PromptTemplate(
        template=PROMPT_TEMPLATE, input_variables=["history", "context", "question", "fallback"]
    )

    result = qa.answer_question("Summarize the findings.")

    assert result["answer"] == "This is the answer."
    assert result["citations"] == [{"document": "paper.pdf", "page": 3}]
