# 🧠 AI Research & Knowledge Assistant

<p align="center">

### Enterprise-Grade RAG Platform for Intelligent Document Understanding

**Upload PDFs • Search Knowledge • Ask Questions • Generate Insights • Analyze Research**

</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)
![TensorFlow](https://img.shields.io/badge/ML-TensorFlow-yellow)
![RAG](https://img.shields.io/badge/AI-RAG-purple)

</p>

---

# 🚀 Overview

**AI Research & Knowledge Assistant** is a production-ready **Retrieval-Augmented Generation (RAG)** platform designed for processing, understanding, and querying large collections of unstructured PDF documents.

It transforms:

* Technical documentation
* Research papers
* Whitepapers
* Academic documents
* Enterprise knowledge bases

into an intelligent conversational knowledge system.

---

# ✨ Key Features

## 📄 Intelligent Document Processing

* Async PDF upload pipeline
* Page-level metadata extraction
* Document lifecycle tracking

Workflow:

```
PENDING
   ↓
PROCESSING
   ↓
PROCESSED / FAILED
```

---

## 🔍 Hybrid Semantic Search

Combines multiple retrieval strategies:

### Dense Retrieval

Powered by:

* ChromaDB
* Sentence Transformers embeddings

### Sparse Retrieval

Powered by:

* BM25 keyword search

### Hybrid Ranking

Combines:

```
Semantic Meaning + Keyword Accuracy
```

for higher-quality retrieval.

---

# 🤖 RAG Question Answering

Ask questions directly against your uploaded documents.

Features:

✅ Context-grounded responses
✅ Document citations
✅ Page references
✅ Hallucination prevention
✅ Safe fallback responses

Example:

```
Question:
"What methodology does this research paper use?"

Answer:

The paper uses a transformer-based approach...

Source:
[Document: research.pdf]
[Page: 12]
```

---

# 📚 Multi-Document Intelligence

Generate:

## Executive Summary

High-level overview for decision makers.

## Technical Summary

Architecture, algorithms, and implementation details.

## Bullet Summary

Quick knowledge extraction.

## Key Takeaways

Important conclusions and findings.

---

# 🧠 AI Document Classification

TensorFlow-powered classifier automatically categorizes documents into domains:

Examples:

* Artificial Intelligence
* Cyber Security
* Cloud Computing
* Robotics
* Data Science

Pipeline:

```
PDF
 ↓
Text Extraction
 ↓
Classifier
 ↓
Domain Category
```

---

# 💬 Conversational Memory

Supports multi-turn conversations.

Example:

```
User:
What approach does this paper use?

Assistant:
The paper proposes a transformer architecture.

User:
What are its limitations?

Assistant:
Based on the previous context...
```

Session-based memory enables natural conversations.

---

# 📊 Analytics Dashboard

Track:

* Total documents
* Total chunks
* Category distribution
* Most queried documents
* Popular questions
* System usage statistics

---

# 🏗️ Architecture

```mermaid
flowchart TD

A[PDF Upload]
-->B[Document Processing]

B
-->C[Chunking]

C
-->D[Embeddings]

D
-->E[ChromaDB Vector Store]

E
-->F[Hybrid Search]

F
-->G[RAG Pipeline]

G
-->H[LLM Generation]

H
-->I[Answer + Citations]
```

---

# 📂 Project Structure

```
ai-research-assistant/

├── config/
│   └── Application settings

├── data/
│   ├── raw_documents/
│   ├── vector_db/
│   └── dataset/

├── models/
│   ├── tf_classifier.h5
│   └── tokenizer

├── src/

│   ├── database/
│   │   └── SQLAlchemy models

│   ├── document_processing/
│   │   └── PDF extraction + chunking

│   ├── ml/
│   │   └── TensorFlow classifier

│   ├── vector_store/
│   │   └── ChromaDB + BM25 search

│   ├── rag/
│   │   └── QA + summarization

│   └── analytics/

├── routes/
│   └── FastAPI endpoints

├── tests/

└── main.py
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/<username>/ai-research-assistant.git

cd ai-research-assistant
```

---

## Create Environment

```bash
python -m venv venv
```

Activate:

### Windows

```bash
venv\Scripts\activate
```

### Linux/Mac

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Environment

Create:

```
.env
```

Add:

```env
OPENAI_API_KEY=your_key

# OR

GOOGLE_API_KEY=your_key
```

---

# ▶️ Run Application

Start FastAPI:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open:

```
http://localhost:8000/docs
```

Swagger API documentation will be available.

---

# 🔌 API Endpoints

| Method | Endpoint            | Description       |
| ------ | ------------------- | ----------------- |
| POST   | `/documents/upload` | Upload PDF        |
| GET    | `/documents/`       | List documents    |
| GET    | `/documents/{id}`   | Document details  |
| DELETE | `/documents/{id}`   | Remove document   |
| POST   | `/search`           | Hybrid search     |
| POST   | `/ask`              | RAG Q&A           |
| POST   | `/analysis/compare` | Compare documents |
| GET    | `/analytics/stats`  | System statistics |

---

# 🧪 Example Usage

## Upload PDF

```bash
curl -X POST \
http://localhost:8000/documents/upload \
-F "file=@paper.pdf"
```

---

## Ask Question

```bash
curl -X POST \
http://localhost:8000/ask \
-H "Content-Type: application/json" \
-d '{"query":"What methodology is used?"}'
```

---

# 🧪 Testing

Run:

```bash
pytest tests/ -v
```

Tests include:

✅ Chunking validation
✅ RAG fallback testing
✅ Dataset preparation
✅ Mocked LLM testing

No API keys required.

---

# 🔌 LLM Support

Supported providers:

| Provider      | Support       |
| ------------- | ------------- |
| OpenAI        | GPT models    |
| Google Gemini | Gemini models |
| Local Models  | Ollama        |

The system automatically selects Gemini when:

```env
GOOGLE_API_KEY
```

is available.

---

# 🔐 Security Notes

⚠️ Never commit:

```
.env
API keys
credentials
private documents
```

If a key is exposed:

1. Revoke immediately.
2. Generate a new key.
3. Update your environment.

---

# 🚀 Future Improvements

* [ ] Streaming responses
* [ ] Multi-user authentication
* [ ] Cloud deployment
* [ ] Advanced reranking models
* [ ] Knowledge graph integration
* [ ] Real-time document monitoring

---

# ⭐ Why This Project?

This project demonstrates a complete AI engineering workflow:

✔ RAG architecture
✔ Vector search
✔ LLM integration
✔ Machine learning classification
✔ Backend API design
✔ Document intelligence
✔ Production-ready evaluation

---

<p align="center">

⭐ If you find this project useful, consider starring the repository!

</p>
