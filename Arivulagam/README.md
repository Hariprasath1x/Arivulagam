# Arivulagam — Phase 1: Document Ingestion & Vector Indexing Foundation

Arivulagam is a local-first, multi-document conversational AI application built with Retrieval-Augmented Generation (RAG). **Phase 1** establishes the environment, multi-format document ingestion, token-aware chunking, local Ollama embedding generation, and ephemeral session-scoped ChromaDB vector indexing, along with a minimal React upload interface.

*(Question-answering, retrieval-augmented generation prompts, and LLM inference with `qwen3.5:4b` are deferred to Phase 2.)*

---

## Architecture Overview

```
┌────────────────────────┐      HTTP (REST / Multipart)      ┌────────────────────────────────────┐
│  React + Vite Frontend │ ─────────────────────────────────▶ │  FastAPI Backend (Python 3.13.14)  │
│  Tailwind + lucide     │ ◀───────────────────────────────── │                                    │
└────────────────────────┘       JSON Ingestion Summary       │  1. DocumentLoader                 │
                                                              │     (PyMuPDF, python-docx, TXT)    │
                                                              │  2. TextChunker                    │
                                                              │     (~700 tokens, 100 overlap)     │
                                                              │  3. OllamaEmbeddingService         │
                                                              │     (nomic-embed-text, 768-dim)    │
                                                              │  4. SessionVectorStore             │
                                                              │     (In-memory ChromaDB)           │
                                                              └──────────────────┬─────────────────┘
                                                                                 │
                                                                                 ▼ HTTP :11434
                                                              ┌────────────────────────────────────┐
                                                              │  Local Ollama Service              │
                                                              │  - nomic-embed-text (768 dims)     │
                                                              │  - qwen3.5:4b (Phase 2 generation) │
                                                              └────────────────────────────────────┘
```

For a detailed design walkthrough of each stage, see [docs/RAG_ARCHITECTURE.md](docs/RAG_ARCHITECTURE.md).

---

## Technology Stack

### Backend
- **Python**: 3.13.14 (via `pyenv`)
- **API Framework**: FastAPI + Uvicorn + Pydantic / pydantic-settings
- **Document Extraction**: PyMuPDF (`pymupdf`), `python-docx`
- **Tokenization**: `tiktoken` (`cl100k_base`, with regex fallback)
- **Vector Store**: ChromaDB (`chromadb.EphemeralClient`)
- **Local Model Client**: `ollama` Python client + `httpx`
- **Testing**: `pytest`

### Models (Local via Ollama)
- **Embeddings**: `nomic-embed-text` (768 dimensions)
- **Generation (Phase 2)**: `qwen3.5:4b`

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
   If the service is not running, start it with:
   ```bash
   ollama serve
   ```
   (Or launch the Ollama macOS desktop app.)
3. **Pull required models**:
   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen3.5:4b
   ```
   Verify installed models:
   ```bash
   ollama list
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
*(If multiple Python versions exist on your system, ensure you use Python 3.13.14, e.g., `$HOME/.pyenv/shims/python -m venv .venv`.)*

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

## Supported Document Formats

| Format | Extension | Extraction Engine | Metadata Preserved |
|---|---|---|---|
| PDF | `.pdf` | PyMuPDF | `filename`, `document_id`, 1-based `page_number`, `page_count` |
| Word | `.docx` | `python-docx` | `filename`, `document_id` (`page_number: null`) |
| Plain Text | `.txt` | UTF-8 / CP1252 / Latin-1 decoder | `filename`, `document_id` (`page_number: null`) |

---

## Session Lifecycle

All uploaded documents belong to an **ephemeral, single-session in-memory ChromaDB collection** (`chromadb.EphemeralClient`):
- Uploading files extracts text, creates token-bounded chunks, generates `nomic-embed-text` vectors, and indexes them into memory.
- Duplicate documents (matching SHA-256 content hash) within the active session are detected and skipped rather than indexed twice.
- Calling `DELETE /api/v1/documents/session` (or clicking **Clear Session** in the UI) deletes the ChromaDB collection and clears all session metadata.
- Restarting the backend also discards all session documents and vectors—nothing is persisted to disk.

---

## Running Tests

```bash
cd Arivulagam/backend
.venv/bin/pytest -v
```
The test suite includes unit tests (with synthetic PDFs, DOCX files with tables, TXT encodings, and mocked Ollama errors) as well as a real integration test (`tests/test_ollama_integration.py`) that exercises `nomic-embed-text` and in-memory ChromaDB end-to-end when local Ollama is running.

---

## Known Limitations (Phase 1)

- **No OCR**: Scanned or image-only PDFs with no extractable text are rejected with an informative error.
- **No Conversational Q&A Yet**: Retrieval-augmented answer generation (`qwen3.5:4b`) and chat UI belong to Phase 2.
- **Ephemeral Single-Session Storage**: Documents are held in memory for a single session and lost when reset or when the backend restarts.
- **Configurable Limits**: Default upload limits are 20 MB per file and 10 files per batch (configurable via `.env`).
