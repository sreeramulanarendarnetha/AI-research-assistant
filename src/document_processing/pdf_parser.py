"""
PDF text extraction with page-level metadata using PyMuPDF (fitz).
"""
from typing import List, Dict, Any
import fitz  # PyMuPDF


class PDFParser:
    def extract_text_with_metadata(self, pdf_path: str, doc_id: str) -> List[Dict[str, Any]]:
        """Extract text page-by-page, preserving page numbers (1-indexed)."""
        doc = fitz.open(pdf_path)
        pages_data = []
        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text").strip()
                if text:
                    pages_data.append({
                        "doc_id": doc_id,
                        "page_number": page_num + 1,
                        "text": text,
                    })
        finally:
            doc.close()
        return pages_data

    def get_page_count(self, pdf_path: str) -> int:
        doc = fitz.open(pdf_path)
        count = len(doc)
        doc.close()
        return count

    def get_full_text(self, pdf_path: str) -> str:
        """Concatenate all page text — useful for classification input."""
        doc = fitz.open(pdf_path)
        try:
            return "\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()
