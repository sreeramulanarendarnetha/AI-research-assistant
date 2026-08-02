"""
Analysis endpoints: single-document multi-tier summarization,
multi-document comparison, and on-demand domain classification.
"""
from typing import List

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.database.models import Document
from src.vector_store.manager import VectorStoreManager
from src.rag.summarizer import DocumentSummarizer
from src.rag.comparator import DocumentComparator
from src.ml.predictor import predict_category

router = APIRouter(prefix="/analysis", tags=["Analysis"])

_vector_store = VectorStoreManager()
_summarizer = DocumentSummarizer(vector_store=_vector_store)
_comparator = DocumentComparator(vector_store=_vector_store)


class CompareRequest(BaseModel):
    doc_ids: List[str]


class ClassifyRequest(BaseModel):
    text: str


@router.get("/summarize/{doc_id}")
def summarize(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    summary = _summarizer.summarize_document(doc_id)
    return {"doc_id": doc_id, "file_name": doc.file_name, "summary": summary}


@router.post("/compare")
def compare(req: CompareRequest, db: Session = Depends(get_db)):
    if len(req.doc_ids) < 2:
        raise HTTPException(status_code=400, detail="Provide at least two doc_ids to compare.")

    docs = db.query(Document).filter(Document.doc_id.in_(req.doc_ids)).all()
    if len(docs) != len(req.doc_ids):
        raise HTTPException(status_code=404, detail="One or more documents not found.")

    file_names = {d.doc_id: d.file_name for d in docs}
    comparison = _comparator.compare_documents(req.doc_ids, file_names=file_names)
    return {"doc_ids": req.doc_ids, "comparison": comparison}


@router.post("/classify")
def classify(req: ClassifyRequest):
    category, confidence = predict_category(req.text)
    if category is None:
        raise HTTPException(
            status_code=503,
            detail="No trained classifier found. Run `python -m src.ml.train_classifier` first.",
        )
    return {"category": category, "confidence": round(confidence, 4)}
