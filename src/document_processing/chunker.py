"""
Recursive-style text chunking that preserves page-level metadata across chunk
boundaries. Uses a fixed chunk size with overlap so semantic context isn't
truncated at page/section boundaries.
"""
from typing import List, Dict, Any


class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def create_chunks(self, pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Split page text into overlapping chunks while preserving page metadata."""
        chunks = []
        chunk_id = 0

        for page in pages_data:
            text = page["text"]
            start = 0
            text_len = len(text)

            if text_len == 0:
                continue

            while start < text_len:
                end = min(start + self.chunk_size, text_len)
                chunk_text = text[start:end].strip()

                if chunk_text:
                    chunks.append({
                        "chunk_id": f"{page['doc_id']}_c{chunk_id}",
                        "doc_id": page["doc_id"],
                        "page_number": page["page_number"],
                        "text": chunk_text,
                    })
                    chunk_id += 1

                if end == text_len:
                    break
                start += (self.chunk_size - self.chunk_overlap)

        return chunks

    def process(self, pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convenience wrapper: pages -> chunks."""
        return self.create_chunks(pages_data)
