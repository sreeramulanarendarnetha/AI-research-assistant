"""
FastAPI application entry point for the AI Research & Knowledge Assistant.
Run with:  uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.settings import settings
from src.database.base import init_db
from routes import document_routes, search_routes, analysis_routes, analytics_routes

app = FastAPI(
    title="AI Research & Knowledge Assistant",
    description=(
        "Production-grade RAG assistant for processing, analyzing, and querying "
        "large repositories of unstructured PDF documents."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "AI Research & Knowledge Assistant",
        "status": "running",
        "docs": "/docs",
        "environment": settings.app_env,
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "ok"}


app.include_router(document_routes.router)
app.include_router(search_routes.router)
app.include_router(analysis_routes.router)
app.include_router(analytics_routes.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.app_host, port=settings.app_port, reload=True)
