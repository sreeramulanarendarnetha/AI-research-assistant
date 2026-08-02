"""
Unit tests for PDF parsing and chunking (no external services required).
"""
from src.document_processing.chunker import DocumentProcessor


def test_create_chunks_basic():
    processor = DocumentProcessor(chunk_size=20, chunk_overlap=5)
    pages_data = [{"doc_id": "doc1", "page_number": 1, "text": "a" * 50}]
    chunks = processor.create_chunks(pages_data)

    assert len(chunks) > 0
    assert all(c["doc_id"] == "doc1" for c in chunks)
    assert all(c["page_number"] == 1 for c in chunks)
    # Every chunk id should be unique
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_create_chunks_preserves_page_numbers():
    processor = DocumentProcessor(chunk_size=100, chunk_overlap=10)
    pages_data = [
        {"doc_id": "doc1", "page_number": 1, "text": "short page one text"},
        {"doc_id": "doc1", "page_number": 2, "text": "short page two text"},
    ]
    chunks = processor.create_chunks(pages_data)
    page_numbers = {c["page_number"] for c in chunks}
    assert page_numbers == {1, 2}


def test_empty_page_skipped():
    processor = DocumentProcessor(chunk_size=50, chunk_overlap=5)
    pages_data = [{"doc_id": "doc1", "page_number": 1, "text": ""}]
    chunks = processor.create_chunks(pages_data)
    assert chunks == []


def test_invalid_overlap_raises():
    import pytest
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=10, chunk_overlap=10)
