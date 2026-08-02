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
# 🏆 AI-Powered Sports Quiz Generator

An intelligent **Retrieval-Augmented Generation (RAG)** application that generates sports quizzes using both a **local vector database (ChromaDB)** and **live web search (DuckDuckGo)**. The application uses an LLM (OpenAI or Google Gemini) to create factually grounded multiple-choice quizzes through an interactive **Streamlit** interface.

---

## 📌 Features

* 🎯 Generate quizzes for multiple sports
* 📚 Retrieve historical sports facts from ChromaDB
* 🌐 Fetch recent sports news using DuckDuckGo Search
* 🤖 Generate AI-powered quizzes using OpenAI or Gemini
* ✅ Display answers and explanations
* 💾 Persistent local vector database
* 🖥️ Interactive Streamlit web application

---

## 🏗️ Project Architecture

```
                User
                  │
                  ▼
          Streamlit Interface
                  │
                  ▼
          Quiz Generation Agent
          ┌────────┴────────┐
          ▼                 ▼
     ChromaDB          DuckDuckGo Search
 (Historical Facts)    (Latest Sports News)
          └────────┬────────┘
                   ▼
            Context Combination
                   ▼
          OpenAI / Gemini LLM
                   ▼
      Multiple Choice Quiz Output
```

---

## 📁 Project Structure

```
sports-quiz-agent/
│
├── .env
├── .gitignore
├── requirements.txt
├── README.md
│
├── data/
│   └── sports_facts.json
│
├── chroma_db/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── search.py
│   └── generator.py
│
└── app.py
```

---

## ⚙️ Technologies Used

* Python 3.9 – 3.11
* Streamlit
* ChromaDB
* DuckDuckGo Search
* OpenAI API (or Google Gemini)
* Sentence Transformers
* Python Dotenv

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/sports-quiz-agent.git

cd sports-quiz-agent
```

---

### 2. Create a virtual environment

#### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

#### macOS/Linux

```bash
python3 -m venv venv

source venv/bin/activate
```

---

### 3. Install dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root.

For OpenAI:

```env
OPENAI_API_KEY=your_openai_api_key
```

Or for Gemini:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your API keys to GitHub.

---

## ▶️ Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will be available at:

```
http://localhost:8501
```

---

## 📚 How It Works

### Step 1 – User Input

The user selects:

* Sport
* Difficulty Level

---

### Step 2 – Historical Retrieval

The application searches ChromaDB for relevant historical sports facts.

Example:

```
Football history
World Cup records
Historic achievements
```

---

### Step 3 – Live Web Search

DuckDuckGo retrieves recent:

* Tournament results
* Championship winners
* Match updates
* Sports news

---

### Step 4 – Context Merging

Historical information and live news are merged into a single context block.

---

### Step 5 – AI Quiz Generation

The LLM generates:

* 3–5 Multiple Choice Questions
* Four answer options
* Correct answer
* Explanation

using only the retrieved context.

---

## 📂 Knowledge Base

Historical facts are stored inside:

```
data/sports_facts.json
```

Example:

```json
{
  "sport": "Football",
  "fact": "The FIFA World Cup was first held in 1930."
}
```

---

## 🧠 Retrieval-Augmented Generation (RAG)

This project follows the RAG workflow:

```
User Query
     │
     ▼
Retrieve Historical Facts (ChromaDB)
     │
     ▼
Retrieve Live News (DuckDuckGo)
     │
     ▼
Combine Context
     │
     ▼
LLM
     │
     ▼
Grounded Quiz
```

---

## 🖥️ User Interface

The Streamlit dashboard allows users to:

* Select a sport
* Choose difficulty
* Generate quizzes
* View explanations
* Inspect retrieved context

---

## 📦 Dependencies

```
streamlit>=1.30.0
chromadb>=0.4.22
duckduckgo-search>=4.4.1
openai>=1.10.0
python-dotenv>=1.0.1
sentence-transformers>=2.3.0
```

Install them using:

```bash
pip install -r requirements.txt
```

---

## 🚀 Future Improvements

* User authentication
* Score tracking
* Timed quizzes
* Leaderboard
* More sports categories
* Image-based questions
* Voice interaction
* Export quizzes as PDF
* OpenAI JSON Mode
* LangChain or LlamaIndex integration

---

## 🛠️ Troubleshooting

### ChromaDB SQLite Error

```bash
pip install pysqlite3-binary
```

Then add:

```python
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
```

at the top of `database.py`.

---

### API Key Not Found

Ensure your `.env` file exists and contains:

```env
OPENAI_API_KEY=your_api_key
```

---

### Empty Search Results

Check your internet connection or retry the DuckDuckGo search.

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Push to your branch.
5. Open a Pull Request.

---

## 📄 License

This project is intended for educational and learning purposes. Add an open-source license (such as the MIT License) if you plan to distribute or publish it.

---

## 👨‍💻 Author

Developed as part of the **Startupbox AI-Powered Sports Quiz Generation Agent Assignment** using Python, Streamlit, ChromaDB, DuckDuckGo Search, and OpenAI/Gemini.
>>>>>>> bfcf67531411770930838ab24f7ddf28eee01a4c
"# AI-Powered-Sports-Quiz-Generator" 
"# AI-Research-Assistant" 
