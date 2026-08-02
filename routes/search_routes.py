"""
Search and question-answering endpoints: raw semantic/hybrid retrieval, and
full RAG question answering with citations and session-based memory.
"""
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.database.models import ChatSession, ChatMessage, QueryLog
from src.vector_store.manager import VectorStoreManager
from src.rag.qa_chain import RAGQuestionAnswering

router = APIRouter(tags=["Search & Question Answering"])

_vector_store = VectorStoreManager()
_qa_chain = RAGQuestionAnswering(vector_store=_vector_store)


class SearchRequest(BaseModel):
    query: str
    k: int = 4
    doc_ids: Optional[List[str]] = None
    mode: str = "hybrid"  # "semantic" | "keyword" | "hybrid"


class AskRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    doc_ids: Optional[List[str]] = None
    top_k: Optional[int] = None


@router.post("/search")
def search(req: SearchRequest):
    if req.mode == "semantic":
        results = _vector_store.semantic_search(req.query, k=req.k, doc_ids=req.doc_ids)
    elif req.mode == "keyword":
        results = _vector_store.keyword_search(req.query, k=req.k, doc_ids=req.doc_ids)
    elif req.mode == "hybrid":
        results = _vector_store.hybrid_search(req.query, k=req.k, doc_ids=req.doc_ids)
    else:
        raise HTTPException(status_code=400, detail="mode must be one of: semantic, keyword, hybrid")

    return {"query": req.query, "mode": req.mode, "results": results}


@router.post("/ask")
def ask(req: AskRequest, db: Session = Depends(get_db)):
    # Resolve or create a chat session for conversational memory.
    session = None
    if req.session_id:
        session = db.query(ChatSession).filter(ChatSession.session_id == req.session_id).first()
    if not session:
        session = ChatSession()
        db.add(session)
        db.commit()
        db.refresh(session)

    history = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session.session_id)
        .order_by(ChatMessage.timestamp.asc())
        .all()
    )
    history_messages = [{"role": m.role, "content": m.content} for m in history]

    result = _qa_chain.answer_question(
        query=req.query,
        history_messages=history_messages,
        doc_ids=req.doc_ids,
        top_k=req.top_k,
    )

    # Persist conversation turn
    db.add(ChatMessage(session_id=session.session_id, role="user", content=req.query))
    db.add(ChatMessage(session_id=session.session_id, role="assistant", content=result["answer"]))

    # Log query for analytics (associate with first cited doc if any)
    doc_id_for_log = req.doc_ids[0] if req.doc_ids else (
        result["citations"][0]["document"] if result["citations"] else None
    )
    db.add(QueryLog(
        session_id=session.session_id,
        doc_id=None,  # citations store file_name, not doc_id; left None unless doc_ids provided
        question=req.query,
        answer=result["answer"],
    ))
    db.commit()

    return {
        "session_id": session.session_id,
        "answer": result["answer"],
        "citations": result["citations"],
    }
