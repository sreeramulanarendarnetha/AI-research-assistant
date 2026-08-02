"""
Centralized application settings loaded from environment variables / .env file.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", protected_namespaces=("settings_",)
    )

    # LLM / Embeddings
    openai_api_key: str = ""
    google_api_key: str = ""
    llm_model: str = "gpt-4o"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_openai_embeddings: bool = False

    # Storage paths
    raw_docs_dir: str = "./data/raw_documents"
    vector_db_dir: str = "./data/vector_db"
    dataset_dir: str = "./data/dataset"
    model_path: str = "./models/tf_classifier.h5"
    tokenizer_path: str = "./models/tokenizer.pickle"
    labels_path: str = "./models/labels.json"

    # Database
    database_url: str = "sqlite:///./data/app.db"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 4

    # App
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000


settings = Settings()
