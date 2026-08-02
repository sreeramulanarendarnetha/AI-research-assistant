"""
Document management endpoints: upload, list, get, delete, reprocess.
Processing (parsing, classification, chunking, indexing) runs in the
background so uploads don't block the event loop.
"""
import os
import uuid
import traceback

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Depends
from sqlalchemy.orm import Session

from config.settings import settings
from src.database.base import get_db
from src.database.models import Document, ProcessingStatus
from src.document_processing.pdf_parser import PDFParser
from src.document_processing.chunker import DocumentProcessor
from src.vector_store.manager import VectorStoreManager
from src.ml.predictor import predict_category

router = APIRouter(prefix="/documents", tags=["Document Management"])

os.makedirs(settings.raw_docs_dir, exist_ok=True)

_parser = PDFParser()
_chunker = DocumentProcessor(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
_vector_store = VectorStoreManager()


def process_pdf_pipeline(doc_id: str, file_path: str, file_name: str):
    """Background task: parse -> classify -> chunk -> embed & index."""
    from src.database.base import SessionLocal
    db = SessionLocal()
    try:
        document = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not document:
            return

        document.processing_status = ProcessingStatus.PROCESSING
        db.commit()

        pages_data = _parser.extract_text_with_metadata(file_path, doc_id)
        document.total_pages = _parser.get_page_count(file_path)

        # Domain classification (best-effort — degrades gracefully if no model trained yet)
        full_text = "\n".join(p["text"] for p in pages_data)
        category, confidence = predict_category(full_text)
        if category:
            document.category = category
            document.category_confidence = int(round((confidence or 0) * 100))

        # Chunking + vector indexing
        chunks = _chunker.create_chunks(pages_data)
        _vector_store.add_chunks(chunks, file_name=file_name)
        document.total_chunks = len(chunks)

        document.processing_status = ProcessingStatus.PROCESSED
        db.commit()
    except Exception as e:  # noqa: BLE001
        db.rollback()
        document = db.query(Document).filter(Document.doc_id == doc_id).first()
        if document:
            document.processing_status = ProcessingStatus.FAILED
            document.error_message = f"{e}\n{traceback.format_exc()[-1000:]}"
            db.commit()
    finally:
        db.close()


@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Uploads a PDF document and triggers background processing."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = str(uuid.uuid4())
    file_path = os.path.join(settings.raw_docs_dir, f"{doc_id}_{file.filename}")

    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)

    document = Document(
        doc_id=doc_id,
        file_name=file.filename,
        file_path=file_path,
        processing_status=ProcessingStatus.PENDING,
    )
    db.add(document)
    db.commit()

    background_tasks.add_task(process_pdf_pipeline, doc_id, file_path, file.filename)

    return {
        "message": "Document uploaded successfully. Processing started.",
        "doc_id": doc_id,
        "file_name": file.filename,
        "status": document.processing_status,
    }


@router.get("/")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.upload_timestamp.desc()).all()
    return [
        {
            "doc_id": d.doc_id,
            "file_name": d.file_name,
            "upload_timestamp": d.upload_timestamp,
            "total_pages": d.total_pages,
            "total_chunks": d.total_chunks,
            "status": d.processing_status,
            "category": d.category,
            "category_confidence": d.category_confidence,
        }
        for d in docs
    ]


@router.get("/{doc_id}")
def get_document(doc_id: str, db: Session = Depends(get_db)):
    d = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not d:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "doc_id": d.doc_id,
        "file_name": d.file_name,
        "upload_timestamp": d.upload_timestamp,
        "total_pages": d.total_pages,
        "total_chunks": d.total_chunks,
        "status": d.processing_status,
        "category": d.category,
        "category_confidence": d.category_confidence,
        "error_message": d.error_message,
    }


@router.delete("/{doc_id}")
def delete_document(doc_id: str, db: Session = Depends(get_db)):
    d = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not d:
        raise HTTPException(status_code=404, detail="Document not found.")

    _vector_store.delete_document(doc_id)

    if os.path.exists(d.file_path):
        os.remove(d.file_path)

    db.delete(d)
    db.commit()
    return {"message": f"Document {doc_id} deleted."}


@router.post("/{doc_id}/reprocess")
def reprocess_document(doc_id: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    d = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not d:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not os.path.exists(d.file_path):
        raise HTTPException(status_code=410, detail="Source file no longer exists on disk.")

    _vector_store.delete_document(doc_id)
    d.processing_status = ProcessingStatus.PENDING
    d.error_message = None
    db.commit()

    background_tasks.add_task(process_pdf_pipeline, doc_id, d.file_path, d.file_name)
    return {"message": "Reprocessing started.", "doc_id": doc_id}
