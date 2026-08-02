<<<<<<< HEAD
# AI Research & Knowledge Assistant

A production-grade, enterprise-ready RAG (Retrieval-Augmented Generation) backend for
processing, analyzing, and querying large repositories of unstructured PDF documents —
technical specs, whitepapers, academic papers, and more.

## Features

- **Document Ingestion & Metadata Tracking** — async PDF upload with page-level metadata and status tracking (`PENDING` → `PROCESSING` → `PROCESSED`/`FAILED`).
- **Semantic & Hybrid Search** — dense vector search (ChromaDB + sentence-transformers) combined with sparse BM25 keyword search.
- **RAG Question Answering** — context-grounded answers with explicit document + page citations, and a strict "I cannot determine the answer..." fallback.
- **Multi-Document Comparison & Summarization** — Executive/Technical/Bullet/Key-Takeaway summaries, and side-by-side comparison across selected documents.
- **TensorFlow Document Classification** — a trainable Keras text classifier that auto-categorizes uploads into domains (AI, Cyber Security, Cloud Computing, Robotics, etc.).
- **Conversational Memory** — session-based multi-turn chat history so follow-ups ("What are *its* limitations?") resolve correctly.
- **System Analytics** — total documents/chunks, category distribution, top-queried documents and questions.

## Project Structure

```
ai-research-assistant/
├── config/                  # Settings (pydantic-settings, .env driven)
├── data/                    # raw_documents/, vector_db/, dataset/
├── models/                  # tf_classifier.h5, tokenizer/labels
├── src/
│   ├── database/            # SQLAlchemy models + session
│   ├── document_processing/ # PDF parsing + chunking
│   ├── ml/                  # TensorFlow classifier: prep, train, predict
│   ├── vector_store/        # ChromaDB + BM25 hybrid search manager
│   ├── rag/                 # QA chain, summarizer, comparator, LLM client
│   └── analytics/           # Usage metrics
├── routes/                  # FastAPI routers
├── tests/                   # pytest unit tests
└── main.py                  # FastAPI app entry point
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# then edit .env and set OPENAI_API_KEY or GOOGLE_API_KEY (one is required for the LLM)

# 4. (Optional but recommended) Train the domain classifier
#    Uses a small bootstrap dataset out of the box — swap in
#    data/dataset/domains.csv (columns: text,label) for real data.
python -m src.ml.train_classifier

# 5. Run the API server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Swagger UI: **http://localhost:8000/docs**

## API Overview

| Method | Endpoint | Description |
|---|---|---|
| POST | `/documents/upload` | Upload a PDF; kicks off background processing |
| GET | `/documents/` | List all documents + status |
| GET | `/documents/{doc_id}` | Get a single document's metadata |
| DELETE | `/documents/{doc_id}` | Delete a document (file + vector index) |
| POST | `/documents/{doc_id}/reprocess` | Re-run the ingestion pipeline |
| POST | `/search` | Semantic / keyword / hybrid search |
| POST | `/ask` | RAG question answering with citations + memory (`session_id`) |
| GET | `/analysis/summarize/{doc_id}` | Multi-tier document summary |
| POST | `/analysis/compare` | Compare 2+ documents |
| POST | `/analysis/classify` | Classify arbitrary text into a domain |
| GET | `/analytics/stats` | System-wide usage stats |
| GET | `/analytics/top-documents` | Most-queried documents |
| GET | `/analytics/top-questions` | Most frequent questions |

## Example Usage

```bash
# Upload a document
curl -X POST http://localhost:8000/documents/upload -F "file=@paper.pdf"

# Ask a question (grounded in retrieved context, with citations)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What methodology does this paper use?"}'

# Follow-up in the same session (memory-aware)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What are its limitations?", "session_id": "<session_id from previous response>"}'
```

## Testing

```bash
pytest tests/ -v
```

Tests cover chunking correctness, RAG fallback behavior (mocked, no live LLM calls),
and dataset-prep utilities for the classifier — so the suite runs without API keys.

## Notes on Local-Only Operation

- The LLM defaults to OpenAI (`gpt-4o`) via LangChain; set `GOOGLE_API_KEY`
  in `.env` to use Gemini instead (e.g. `LLM_MODEL=gemini-1.5-pro`) — every
  LLM call (QA, summarization, comparison) routes through the single
  `get_llm()` in `src/rag/llm_client.py`, which picks Gemini ahead of
  OpenAI automatically whenever a Google key is present. No other code
  changes needed.
- To run fully offline/local instead, swap `src/rag/llm_client.py`'s
  `ChatOpenAI`/`ChatGoogleGenerativeAI` for
  `langchain_community.chat_models.ChatOllama` pointed at a local Llama-3/Mistral model.
- Embeddings default to a local `sentence-transformers` model (no API key needed).

> ⚠️ Never commit `.env` or paste a real API key into a chat/issue/PR —
> treat any key that leaks that way as compromised and rotate it
> immediately in the provider's console.
=======
