# Arivulagam — Local Grounded Multi-Document RAG Chatbot

Arivulagam is a local-first, multi-document conversational AI application built with Retrieval-Augmented Generation (RAG). Users can upload PDF, DOCX, and TXT documents into an active session, ask natural-language questions across their combined contents, inspect verified source citations (with PDF page numbers), and receive honest abstentions when the documents lack sufficient evidence.

---

## Architecture Overview

```
┌────────────────────────┐      HTTP (REST / JSON / Multipart)     ┌────────────────────────────────────┐
│  React + Vite Frontend │ ──────────────────────────────────────▶ │  FastAPI Backend (Python 3.13.14)  │
│  Tailwind + lucide     │ ◀────────────────────────────────────── │                                    │
└────────────────────────┘   Upload Summary & Grounded Citations   │  Ingestion:                        │
                                                                   │   - DocumentLoader (PDF/DOCX/TXT)  │
                                                                   │   - TextChunker (~700 tok / 100 ovl)│
                                                                   │   - OllamaEmbeddingService           │
                                                                   │   - SessionVectorStore (ChromaDB)    │
                                                                   │                                    │
                                                                   │  Grounded Q&A (/api/v1/chat):      │
                                                                   │   - RetrievalService (top-k + filter)│
                                                                   │   - OllamaGenerationService (Qwen)   │
                                                                   │   - Citation ID validator & fallback │
                                                                   └──────────────────┬─────────────────┘
                                                                                      │
                                                                                      ▼ HTTP :11434
                                                                   ┌────────────────────────────────────┐
                                                                   │  Local Ollama Service              │
                                                                   │  - nomic-embed-text (768 dims)     │
                                                                   │  - qwen3.5:4b (grounded generation)│
                                                                   └────────────────────────────────────┘
```

For the full 11-stage pipeline breakdown and hallucination-control design, see [docs/RAG_ARCHITECTURE.md](docs/RAG_ARCHITECTURE.md).

---

## Technology Stack

### Backend
- **Python**: 3.13.14 (via `pyenv`)
- **API Framework**: FastAPI + Uvicorn + Pydantic / pydantic-settings
- **Document Extraction**: PyMuPDF (`pymupdf`), `python-docx`
- **Tokenization**: `tiktoken` (`cl100k_base`, with regex fallback)
- **Vector Store**: ChromaDB (`chromadb.EphemeralClient`, cosine distance)
- **Local Model Client**: `ollama` Python client + `httpx`
- **Testing**: `pytest`

### Local Models (via Ollama)
- **Embeddings**: `nomic-embed-text` (verified 768 dimensions)
- **Generation**: `qwen3.5:4b`

### Frontend
- **React 19** + **Vite** (JavaScript)
- **Tailwind CSS v4**
- **lucide-react**

---

## Ollama Prerequisites & Required Models

1. **Install Ollama** (macOS): download from [https://ollama.com](https://ollama.com) or install via Homebrew (`brew install ollama`).
2. **Verify Ollama service is running**:
   ```bash
   ollama list
   curl -s http://127.0.0.1:11434/api/tags
   ```
   If not running, start it with:
   ```bash
   ollama serve
   ```
3. **Pull required models**:
   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen3.5:4b
   ```

---

## Dependency Installation

### Backend
```bash
cd Arivulagam/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
*(If multiple Python versions are installed, create `.venv` with Python 3.13.14, e.g., `$HOME/.pyenv/shims/python -m venv .venv`.)*

### Frontend
```bash
cd Arivulagam/frontend
npm install
```

---

## Running the Application

### 1. Start Ollama (if not already running)
```bash
ollama serve
```

### 2. Start Backend API Server
```bash
cd Arivulagam/backend
.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Health check: `http://127.0.0.1:8000/health`

### 3. Start Frontend Dev Server
```bash
cd Arivulagam/frontend
npm run dev
```
Open `http://localhost:5173` in your browser. Vite proxies `/api` and `/health` requests to `http://127.0.0.1:8000`.

---

## How to Use Arivulagam

1. **Upload Documents**: Select one or more `.pdf`, `.docx`, or `.txt` files and click **Ingest Documents**. Documents are validated, extracted, chunked (~700 tokens), embedded with `nomic-embed-text`, and indexed into the in-memory session store.
2. **Ask Questions**: Type a natural-language question in the chat panel and click **Send** (`POST /api/v1/chat`).
3. **Inspect Citations**: Supported answers display a **Grounded Answer** badge and expandable **Supporting Sources** cards showing the original filename, 1-based PDF page number (or `Page unavailable` for DOCX/TXT), chunk ID, and retrieved excerpt. Citations are mapped strictly by the backend from verified retrieved chunk IDs—never invented by the LLM.
4. **Abstention Behavior**: When no documents are uploaded, no retrieved chunks meet the cosine-distance relevance threshold (`<= 0.50`), the model flags insufficient evidence, or generated citation IDs fail validation, Arivulagam abstains explicitly (`Insufficient Evidence · Abstained`) rather than guessing from external knowledge.
5. **Clear Session**: Click **Clear Session** (`DELETE /api/v1/documents/session`) to delete the ChromaDB collection, clear uploaded document metadata, and clear the conversation state.

---

## Supported Document Formats

| Format | Extension | Extraction Engine | Metadata Preserved |
|---|---|---|---|
| PDF | `.pdf` | PyMuPDF | `filename`, `document_id`, 1-based `page_number`, `page_count` |
| Word | `.docx` | `python-docx` | `filename`, `document_id` (`page_number: null`) |
| Plain Text | `.txt` | UTF-8 / CP1252 / Latin-1 decoder | `filename`, `document_id` (`page_number: null`) |

---

## Running Tests

```bash
cd Arivulagam/backend
.venv/bin/pytest -v
```
The suite includes unit tests (ingestion, chunking, mocked embeddings, vector store, retrieval filtering, generation & citation validation, grounding scenarios, and API errors) plus real local Ollama integration tests (`tests/test_ollama_integration.py`) exercising `nomic-embed-text`, ChromaDB, and `qwen3.5:4b`.

Build frontend production bundle:
```bash
cd Arivulagam/frontend
npm run build
```

---

## Known Limitations

- **No OCR**: Scanned or image-only PDFs with no extractable text are rejected.
- **Ephemeral Single-Session Storage**: Uploaded documents, embeddings, and chat conversation live only in memory for the active session and are lost on session reset or server restart.
- **RAG Reduces, Does Not Eliminate Hallucinations**: A `4B` local model can still misinterpret complex phrasing inside retrieved passages; strict citation validation and abstention guardrails mitigate but cannot guarantee 100% factual perfection.
- **Configurable Retrieval Threshold**: The initial cosine-distance threshold (`0.50` for `nomic-embed-text`) balances recall on multi-sentence chunks against off-topic rejection, and may require tuning for specialized corpora.
- **Configurable Upload Limits**: Default limits are 20 MB per file and 10 files per batch (`.env`).
