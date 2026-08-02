"""
Computes system-wide usage analytics: document counts, chunk totals,
category distribution, and top-queried documents.
"""
from collections import Counter
from typing import Dict, Any

from sqlalchemy.orm import Session
from sqlalchemy import func

from src.database.models import Document, QueryLog, ProcessingStatus


def get_system_stats(db: Session) -> Dict[str, Any]:
    total_documents = db.query(Document).count()
    processed_documents = db.query(Document).filter(
        Document.processing_status == ProcessingStatus.PROCESSED
    ).count()
    failed_documents = db.query(Document).filter(
        Document.processing_status == ProcessingStatus.FAILED
    ).count()
    total_chunks = db.query(func.sum(Document.total_chunks)).scalar() or 0
    total_queries = db.query(QueryLog).count()

    category_rows = (
        db.query(Document.category, func.count(Document.doc_id))
        .filter(Document.category.isnot(None))
        .group_by(Document.category)
        .all()
    )
    category_distribution = {cat: count for cat, count in category_rows}

    return {
        "total_documents": total_documents,
        "processed_documents": processed_documents,
        "failed_documents": failed_documents,
        "total_chunks_indexed": int(total_chunks),
        "total_queries": total_queries,
        "category_distribution": category_distribution,
    }


def get_top_queried_documents(db: Session, limit: int = 5):
    rows = (
        db.query(Document.doc_id, Document.file_name, func.count(QueryLog.id).label("query_count"))
        .join(QueryLog, QueryLog.doc_id == Document.doc_id)
        .group_by(Document.doc_id, Document.file_name)
        .order_by(func.count(QueryLog.id).desc())
        .limit(limit)
        .all()
    )
    return [
        {"doc_id": r[0], "file_name": r[1], "query_count": r[2]}
        for r in rows
    ]


def get_top_questions(db: Session, limit: int = 10):
    rows = db.query(QueryLog.question).order_by(QueryLog.timestamp.desc()).limit(200).all()
    counter = Counter(r[0] for r in rows)
    return [{"question": q, "count": c} for q, c in counter.most_common(limit)]
