"""
System analytics endpoints: usage stats, indexed chunk totals, category
distribution, and top-queried documents / questions.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.vector_store.manager import VectorStoreManager
from src.analytics import metrics as metrics_module

router = APIRouter(prefix="/analytics", tags=["Analytics"])

_vector_store = VectorStoreManager()


@router.get("/stats")
def system_stats(db: Session = Depends(get_db)):
    stats = metrics_module.get_system_stats(db)
    stats["vector_index_size"] = _vector_store.count()
    return stats


@router.get("/top-documents")
def top_documents(limit: int = 5, db: Session = Depends(get_db)):
    return metrics_module.get_top_queried_documents(db, limit=limit)


@router.get("/top-questions")
def top_questions(limit: int = 10, db: Session = Depends(get_db)):
    return metrics_module.get_top_questions(db, limit=limit)
