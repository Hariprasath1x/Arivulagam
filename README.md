# Arivulagam (அறிவுலகம்)

**Local, Grounded Multi-Document Retrieval-Augmented Generation (RAG) Chatbot**

*Arivulagam* (**அறிவுலகம்** — *"World of Knowledge"*) is a local-first AI document question-answering application. Upload your documents, ask questions, and receive answers grounded in the information contained in those documents, with source references. When sufficient evidence is unavailable, the system abstains instead of inventing an answer.

---

## Table of Contents

- [1. Project Overview & Problem Solved](#1-project-overview--problem-solved)
- [2. Key Implemented Features](#2-key-implemented-features)
- [3. Technology Stack](#3-technology-stack)
- [4. High-Level System Architecture](#4-high-level-system-architecture)
- [5. Document Ingestion Workflow](#5-document-ingestion-workflow)
- [6. Question Answering / RAG Workflow](#6-question-answering--rag-workflow)
- [7. Detailed Sequence Diagram](#7-detailed-sequence-diagram)
- [8. Grounding and Abstention Workflow](#8-grounding-and-abstention-workflow)
- [9. Session Lifecycle](#9-session-lifecycle)
- [10. How Does Arivulagam Work?](#10-how-does-arivulagam-work)
- [11. Why RAG Instead of Fine-Tuning?](#11-why-rag-instead-of-fine-tuning)
- [12. Important Technical Concepts](#12-important-technical-concepts)
- [13. Prerequisites](#13-prerequisites)
- [14. One-Command Startup](#14-one-command-startup)
- [15. Manual Development Setup](#15-manual-development-setup)
- [16. Configuration](#16-configuration)
- [17. Development and Verification Status](#17-development-and-verification-status)
- [18. Known Limitations](#18-known-limitations)
- [19. Future Improvements](#19-future-improvements)

---

## 1. Project Overview & Problem Solved

General-purpose Large Language Models (LLMs) answer questions from their pre-trained parametric memory. When asked about private files, internal reports, or newly authored notes, they either lack the information or confidently guess (*hallucinate*).

**Arivulagam** addresses this problem for multi-document analysis while keeping all data local on your machine:

- **Strict Context Grounding:** Answers are generated using retrieved passages from the documents you upload in the active session, rather than unrestricted model memory.
- **Verifiable Citations:** Supported answers include backend-validated source metadata (filename, 1-based PDF page number when applicable, chunk ID, and passage excerpt).
- **Honest Abstention:** When no uploaded document contains sufficient relevant evidence, Arivulagam explicitly abstains rather than fabricating an answer.
- **Privacy & Local Execution:** Extraction, embedding, vector indexing, and LLM generation all run locally through Python, ChromaDB, and Ollama—no external cloud APIs receive your files.

> **Important Note on Accuracy:** Grounded RAG significantly reduces unsupported claims compared to ungrounded LLM chat, but it does not eliminate hallucinations completely. Always review the attached source citations for high-stakes decisions.

---

## 2. Key Implemented Features

- **Multi-format document uploads:** Supports `.pdf`, `.docx`, and `.txt` files (single or multi-file batch uploads).
- **Multi-document question answering:** Queries across all documents currently indexed in the active session.
- **PDF page-aware extraction:** Extracts PDF text page by page with PyMuPDF and preserves 1-based page numbers (while flagging scanned PDFs without extractable text).
- **DOCX paragraph & table extraction:** Extracts both paragraphs and structured tables from Word documents using `python-docx`.
- **Token-aware chunking with overlap:** Splits extracted text into ~700-token chunks with 100-token overlap via `tiktoken` (`cl100k_base`).
- **Local embedding generation:** Converts document chunks and user questions into 768-dimensional vectors locally using `nomic-embed-text` through Ollama.
- **Semantic vector retrieval:** Searches an in-memory ChromaDB collection using cosine distance with configurable `top_k` (`5`) and relevance filtering (`<= 0.50`).
- **Local LLM answer generation:** Generates structured JSON responses using `qwen3.5:4b` through Ollama (`temperature=0.0`).
- **Evidence-grounded responses & citations:** Returns answers backed by backend-resolved source filenames, PDF page numbers (or `"Page unavailable"` for DOCX/TXT), chunk IDs, and excerpts.
- **Abstention on insufficient evidence:** Abstains when the session is empty, no chunks pass the relevance filter, Qwen reports insufficient evidence, or generated citation IDs fail validation.
- **Conflicting information reporting:** Prompted to explain disagreements and cite all conflicting passages when uploaded documents state different values.
- **Ephemeral session-scoped storage & Clear Session:** Keeps documents only in memory for the active session and wipes indexed vectors, document metadata, and UI chat state on reset.
- **One-command startup:** Root-level `./start.sh` validates prerequisites and launches both the FastAPI backend and React/Vite frontend together.

---

## 3. Technology Stack

| Layer | Technology | Responsibility |
|---|---|---|
| **Frontend** | React 19, Vite 6, Tailwind CSS v4, lucide-react | Upload UI, active session view, chat interface, citation & abstention display |
| **Backend** | Python 3.13, FastAPI, Uvicorn, Pydantic | REST API (`/health`, `/api/v1/documents/*`, `/api/v1/chat`) and RAG orchestration |
| **PDF Parsing** | PyMuPDF (`pymupdf`) | Page-by-page PDF text extraction and page-number tracking |
| **DOCX Parsing** | `python-docx` | Body paragraph and table text extraction |
| **Chunking** | `tiktoken` (`cl100k_base`, regex fallback) | Token-bounded text splitting with configurable overlap |
| **Embeddings** | `nomic-embed-text` (via Ollama) | 768-dimensional semantic vector representation for chunks and queries |
| **Vector Database** | ChromaDB (`EphemeralClient`, cosine space) | In-memory similarity search and session-scoped vector indexing |
| **LLM Runtime** | Ollama (`ollama` Python client, `httpx`) | Local execution host for both embedding and generation models |
| **Generation Model** | `qwen3.5:4b` | Grounded answer generation and structured JSON citation output |
| **Testing** | `pytest` | Unit, grounding, API, and live local Ollama integration tests |

---

## 4. High-Level System Architecture

Arivulagam separates **document ingestion** (preparing and indexing files) from **question answering** (retrieving relevant evidence and generating a grounded answer). Both stages call local models hosted by Ollama: `nomic-embed-text` handles vector embeddings exclusively, while `qwen3.5:4b` handles answer generation exclusively.

### Repository Structure

```text
Arivulagam/
├── backend/          # FastAPI API, ingestion, chunking, embeddings, ChromaDB, Qwen RAG, pytest suite
├── frontend/         # React + Vite + Tailwind CSS application
├── docs/             # Architecture documentation (docs/RAG_ARCHITECTURE.md)
├── README.md         # Project overview, diagrams, setup, and verification status
├── start.sh          # One-command local launcher
└── .gitignore
```

For the detailed 11-stage backend pipeline notes, see [docs/RAG_ARCHITECTURE.md](docs/RAG_ARCHITECTURE.md).

```mermaid
flowchart LR
    User["User (Browser)"] <-->|"Upload Files / Ask Questions"| FE["React + Vite Frontend (:5173)"]
    FE <-->|"REST API (/api, /health)"| API["FastAPI Backend (:8000)"]

    subgraph Ingestion["Document Ingestion Pipeline"]
        Loader["DocumentLoader (PDF / DOCX / TXT)"] --> Chunker["TextChunker (~700 tokens, 100 overlap)"]
    end

    subgraph RAG["Question Answering Pipeline"]
        Retriever["RetrievalService (top_k=5, dist <= 0.50)"] --> Generator["OllamaGenerationService + Citation Validator"]
    end

    subgraph Storage["Session Vector Store"]
        Chroma[("ChromaDB EphemeralClient (Cosine Space)")]
    end

    subgraph Ollama["Local Ollama Service (:11434)"]
        EmbedModel["nomic-embed-text (Embeddings Only, 768-dim)"]
        GenModel["qwen3.5:4b (Answer Generation Only)"]
    end

    API --> Loader
    Chunker -->|"Chunk Texts"| EmbedModel
    EmbedModel -->|"768-dim Vectors"| Chroma

    API --> Retriever
    Retriever -->|"Query Text"| EmbedModel
    EmbedModel -->|"Query Vector"| Chroma
    Chroma -->|"Candidate Chunks + Metadata"| Retriever
    Retriever -->|"Filtered Evidence"| Generator
    Generator <-->|"Prompt + Structured JSON"| GenModel
    Generator -->|"Grounded Answer + Sources / Abstention"| API
```

---

## 5. Document Ingestion Workflow

When files are uploaded to `POST /api/v1/documents/upload`, Arivulagam validates the entire batch before indexing so failed files are never silently skipped.

```mermaid
flowchart TD
    Start["User Uploads 1..N Files"] --> ValidateBatch["Validate Batch Count (<= 10), Extension, Size (<= 20 MB), Non-Empty"]
    ValidateBatch -->|"Unsupported Extension"| ErrUnsupported["Reject: HTTP 415 Unsupported Format"]
    ValidateBatch -->|"0 Bytes or Too Large"| ErrSize["Reject: HTTP 400 / 413"]
    ValidateBatch -->|"Valid Metadata"| RouteFormat{"Detect File Format"}

    RouteFormat -->|".pdf"| ExtractPDF["PyMuPDF: Extract Page by Page (Preserve 1-based page_number)"]
    ExtractPDF -->|"Invalid Header / Corrupt"| ErrCorruptPDF["Reject: HTTP 400 Corrupt PDF"]
    ExtractPDF -->|"0 Text Pages"| ErrScanned["Reject: HTTP 422 Scanned PDF (No OCR Support)"]
    ExtractPDF -->|"Extracted Pages"| DedupCheck

    RouteFormat -->|".docx"| ExtractDOCX["python-docx: Extract Paragraphs & Tables (page_number = None)"]
    ExtractDOCX -->|"Invalid Archive / Empty"| ErrDOCX["Reject: HTTP 400 / 422"]
    ExtractDOCX -->|"Extracted Text"| DedupCheck

    RouteFormat -->|".txt"| ExtractTXT["Decode UTF-8 / CP1252 / Latin-1 (Reject Binary, page_number = None)"]
    ExtractTXT -->|"Binary / Empty"| ErrTXT["Reject: HTTP 400"]
    ExtractTXT -->|"Extracted Text"| DedupCheck

    DedupCheck{"Already in Active Session? (SHA-256 document_id)"}
    DedupCheck -->|"Yes"| SkipDup["Mark 'already_indexed' (Skip Re-indexing)"]
    DedupCheck -->|"No"| Chunk["TextChunker: Split into ~700-token Chunks (100-token overlap)"]

    Chunk --> Embed["OllamaEmbeddingService: Batch Embed via nomic-embed-text (768-dim)"]
    Embed -->|"Ollama Down / Model Missing"| ErrEmbed["Abort Batch: HTTP 503 / 502 (Session Unchanged)"]
    Embed -->|"Valid Vectors"| Store["Store Chunks, Vectors & Metadata in Session ChromaDB"]
    Store --> Ready["Return Ingestion Summary (Document Ready for Q&A)"]
```

---

## 6. Question Answering / RAG Workflow

Every question sent to `POST /api/v1/chat` passes through two independent safety checks: **retrieval relevance filtering** (based on cosine distance, which measures semantic proximity rather than probability of correctness) and **model-level grounding + citation validation**.

```mermaid
flowchart TD
    Q["User Submits Question"] --> ValQ["Validate Non-Empty Question (ChatRequest)"]
    ValQ --> CheckDocs{"Active Session Has Indexed Chunks?"}
    CheckDocs -->|"No"| AbsNoDocs["Abstain: 'abstained_no_documents'"]
    CheckDocs -->|"Yes"| EmbedQ["Embed Question via nomic-embed-text"]

    EmbedQ --> QueryDB["Query ChromaDB (top_k = 5, Cosine Distance)"]
    QueryDB --> Filter["Filter Chunks: Non-Empty Text & Cosine Distance <= 0.50"]
    Filter --> CheckRel{"Any Chunks Passed Filter?"}

    CheckRel -->|"No (Retrieval Filtering)"| AbsRetrieval["Abstain: 'abstained_insufficient_evidence'"]
    CheckRel -->|"Yes"| BuildCtx["Wrap Filtered Chunks in Tagged document_evidence Blocks (E1..En)"]

    BuildCtx --> CallQwen["Call Local qwen3.5:4b (Structured JSON Schema, temperature=0.0)"]
    CallQwen --> ParseJSON{"Valid JSON Payload? (1 Retry on Malformed)"}
    ParseJSON -->|"No"| AbsMalformed["Abstain: 'abstained_malformed_output'"]
    ParseJSON -->|"Yes"| ModelAbs{"Model Set abstained = true?"}

    ModelAbs -->|"Yes (Model-Level Abstention)"| AbsModel["Abstain: 'abstained_by_model' (sources = [])"]
    ModelAbs -->|"No"| ValidateCites["Validate citation_ids Against Backend Evidence Map (Discard Invalid IDs)"]

    ValidateCites --> AnyValid{"At Least 1 Valid Citation ID?"}
    AnyValid -->|"No (1 Citation Retry Failed)"| AbsUnverified["Abstain: 'abstained_unverified_citations' (sources = [])"]
    AnyValid -->|"Yes"| MapMeta["Map Valid IDs to Authoritative Backend Chunk Metadata"]

    MapMeta --> ReturnAns["Return Answer + Verified Sources to Frontend"]
    ReturnAns --> Display["Frontend Displays Grounded Answer Badge & Expandable Source Cards"]
```

---

## 7. Detailed Sequence Diagram

The diagram below traces the complete lifecycle of uploading documents and answering a question across all system components.

```mermaid
sequenceDiagram
    actor U as User
    participant FE as React Frontend
    participant API as FastAPI Backend
    participant LC as Loader & Chunker
    participant EMB as Embedding Service
    participant DB as ChromaDB (Session)
    participant LLM as Ollama / Qwen (qwen3.5:4b)

    Note over U,DB: Document Ingestion
    U->>FE: Select PDF/DOCX/TXT files & click Ingest
    FE->>API: POST /api/v1/documents/upload (multipart)
    API->>LC: Validate & extract text + page metadata
    LC-->>API: ExtractedDocument + TextChunks
    API->>EMB: embed_texts(chunk_texts) [nomic-embed-text]
    EMB-->>API: 768-dim embedding vectors
    API->>DB: Add ids, vectors, texts, metadata
    API-->>FE: Upload summary (no raw document body)
    FE-->>U: Show indexed documents in Active Session

    Note over U,LLM: Grounded Question Answering
    U->>FE: Enter question & click Send
    FE->>API: POST /api/v1/chat {question}
    API->>EMB: embed_query(question) [nomic-embed-text]
    EMB-->>API: Query vector (768-dim)
    API->>DB: query(query_vector, top_k=5)
    DB-->>API: Candidate chunks + cosine distances + metadata
    API->>API: Filter chunks (distance <= 0.50)

    alt No documents or no chunks pass threshold
        API-->>FE: 200 {abstained: true, sources: [], status: abstained_*}
        FE-->>U: Display Abstention Badge (no sources)
    else Filtered evidence available
        API->>API: Build untrusted document_evidence context (E1..En)
        API->>LLM: chat(system_prompt, context, question, format=schema)
        LLM-->>API: JSON {answer, citation_ids, abstained}
        API->>API: Validate citation_ids & map to backend metadata
        API-->>FE: 200 {answer, abstained, sources, retrieval_count}
        FE-->>U: Display Answer + Sources (filename, PDF page / unavailable)
    end
```

---

## 8. Grounding and Abstention Workflow

Arivulagam enforces strict provenance checks on citations and fails safely to abstention when verification fails:

```mermaid
flowchart TD
    Start["Retrieved Chunks Passed Cosine Filter (<= 0.50)"] --> AskLLM["Send Untrusted Evidence + Grounded System Prompt to qwen3.5:4b"]
    AskLLM --> RawResp{"Non-Empty Valid JSON?"}
    RawResp -->|"No"| RetrySchema["Retry Once: Request Strict JSON Schema"]
    RetrySchema -->|"Still Invalid"| FailMalformed["Abstain: 'abstained_malformed_output'"]
    RetrySchema -->|"Valid"| CheckAbstain

    RawResp -->|"Yes"| CheckAbstain{"parsed.abstained == true?"}
    CheckAbstain -->|"Yes"| ModelAbstain["Abstain: 'abstained_by_model' (sources = [])"]
    CheckAbstain -->|"No"| FilterIDs["Keep Only citation_ids Present in Supplied Evidence Map"]

    FilterIDs --> HasValid{"Valid Citations Remaining > 0?"}
    HasValid -->|"Yes"| Resolve["Resolve Real Metadata (filename, page_number, chunk_id, excerpt)"]
    Resolve --> Verified["Return Grounded Answer + Verified Sources"]

    HasValid -->|"No"| RetryCite["Retry Once: Require Valid IDs [E1..] or abstained=true"]
    RetryCite -->|"Valid IDs Returned"| Resolve
    RetryCite -->|"Still Missing Valid IDs or Abstained"| ForceAbstain["Force Safe Abstention: 'abstained_unverified_citations'"]
```

> **Transparency on Citation Validation:** Citation validation guarantees **source provenance**—every cited source is guaranteed to be an actual chunk retrieved for that query, with filename and page metadata read exclusively from the backend. It does **not** perform automated NLI/entailment checking to prove that every phrase in `answer` is logically entailed by the cited passage.

---

## 9. Session Lifecycle

All uploaded documents and conversation messages exist only for the current in-memory session.

```mermaid
flowchart TD
    Init["Backend Starts -> Empty SessionVectorStore (Unique Ephemeral Collection)"] --> Upload["User Uploads Documents -> Indexed in Memory"]
    Upload --> Active["Active Session: Documents & Vectors Queryable via /api/v1/chat"]
    Active -->|"Upload More Files"| Upload
    Active -->|"Ask Questions"| Active
    Active -->|"User Clicks 'Clear Session' (DELETE /api/v1/documents/session)"| ResetBackend["Backend Deletes ChromaDB Collection, Recreates Empty Collection & Clears Metadata"]
    ResetBackend --> ResetUI["Frontend Clears Document List, Chat Messages, Input & Errors"]
    ResetUI --> Init
    Active -->|"Backend Process Restarted"| Init
```

Because `SessionVectorStore` uses `chromadb.EphemeralClient()` with a per-instance collection name (`arivulagam_session_<id>`), nothing is persisted to disk, and resetting or restarting immediately discards all documents and embeddings.

---

## 10. How Does Arivulagam Work?

To understand how Arivulagam answers questions without guessing, imagine an **illustrative example** where you upload a PDF textbook chapter about **Tree Data Structures** *(note: this is an example scenario—no sample PDF is bundled in the repository)*.

### Example 1: Question Supported by the Document
Suppose you ask:
> *"What is Tree DS?"*

1. **Question Embedding:** Arivulagam converts *"What is Tree DS?"* into a 768-number semantic vector using `nomic-embed-text`.
2. **Retrieval:** ChromaDB compares that vector against all indexed document chunks and finds the passages explaining hierarchical nodes, roots, and edges (say, on Page 2 of `data_structures.pdf`) with a cosine distance well below `0.50`.
3. **Grounded Generation:** FastAPI wraps those retrieved passages in `<document_evidence id="E1" filename="data_structures.pdf" page="2">` tags and asks `qwen3.5:4b` to answer using **only** that evidence.
4. **Verified Response:** Qwen returns an answer citing `E1`. The backend verifies that `E1` was genuinely supplied, maps it back to `data_structures.pdf` (Page 2), and the UI displays the **Grounded Answer** along with an expandable source card.

### Example 2: Question Absent from the Document
Now suppose you ask:
> *"What is Graph DS?"*

If your uploaded PDF only covers Trees and contains nothing about Graphs:
1. ChromaDB searches for chunks similar to *"Graph DS"*, and the closest chunks still exceed the `0.50` cosine-distance relevance threshold (or, if some general data-structure intro chunk passes, Qwen inspects it and sees no definition of Graph DS).
2. Either the **retrieval filter** (`abstained_insufficient_evidence`) or **Qwen** (`abstained_by_model`) abstains.
3. The UI displays an **Insufficient Evidence · Abstained** badge stating that the uploaded documents do not provide enough information—instead of pulling a textbook definition of Graphs from Qwen's pre-training memory.

---

## 11. Why RAG Instead of Fine-Tuning?

- **What RAG Means:** *Retrieval-Augmented Generation* retrieves relevant snippets from your documents at query time and places them directly into the prompt so the LLM reads them before answering.
- **Why Embed Documents & Use a Vector Database:** Keyword search misses paraphrases (for example, *"when was it founded?"* vs. *"established in 2015"*). Embeddings capture semantic meaning as vectors, and a vector database (ChromaDB) finds the closest passages in milliseconds across many pages.
- **Why Retrieve Before Generating:** A 4B local model has a limited context window and shouldn't ingest entire books on every question. Retrieving only the top 5 relevant chunks keeps prompts fast, focused, and easy to cite.
- **Why Fine-Tuning Was Unnecessary:** Fine-tuning updates model weights to bake in static knowledge—it is slow, requires training datasets, cannot easily forget deleted user files, and cannot cite an exact page number from a PDF uploaded five seconds ago. RAG handles dynamic, user-supplied files immediately and supports session reset cleanly.

---

## 12. Important Technical Concepts

- **Embeddings:** Numerical vector representations (768 floats in `nomic-embed-text`) that capture the semantic meaning of text so related concepts sit near each other in vector space.
- **Semantic Similarity:** Measuring how close two pieces of text are in meaning rather than exact word overlap.
- **Cosine Distance:** A measure of angle separation between vectors (`1 - cosine_similarity`). Lower distance means higher similarity (`0.0` = identical direction, `1.0` = orthogonal). It is a geometric similarity measure, **not** a percentage probability that an answer is correct.
- **Chunking & Overlap:** Splitting long documents into ~700-token passages with 100 tokens shared between adjacent chunks so sentences or facts near a boundary aren't cut in half.
- **Vector Database:** A specialized index (ChromaDB here) that stores vectors alongside raw text and metadata for fast nearest-neighbor search.
- **Retrieval-Augmented Generation (RAG):** Combining semantic retrieval over external documents with LLM generation conditioned strictly on the retrieved passages.
- **Grounded Generation:** Prompting and structuring an LLM to answer exclusively from supplied evidence rather than general knowledge.
- **Citation Validation:** Programmatically checking that every source ID returned by the LLM matches an actual chunk provided in that request before showing citations to the user.
- **Abstention:** Explicitly declining to answer when supporting evidence is missing, filtered out, or fails citation validation.

---

## 13. Prerequisites

- **OS:** macOS (tested on Apple Silicon M5, 16 GB RAM).
- **Python:** `3.13` (tested with `3.13.14` via `pyenv`).
- **Node.js & npm:** Verified with Node `v26.11.0` and npm `11.20.0`.
- **Ollama:** Installed and running locally (`ollama serve` or Ollama macOS app).
- **Required Local Ollama Models:**
  - `qwen3.5:4b` (generation)
  - `nomic-embed-text` (embeddings)

Pull and verify the required models before starting Arivulagam:

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
ollama list
```

Ensure both `nomic-embed-text` and `qwen3.5:4b` appear in the `ollama list` output.

---

## 14. One-Command Startup

From the **repository root** (where `start.sh` is located), run:

```bash
./start.sh
```

### What `start.sh` Does
1. **Validates directories & manifests:** Confirms `backend/`, `frontend/`, `backend/requirements.txt`, `frontend/package.json`, and `frontend/package-lock.json` exist.
2. **Checks toolchains & dependencies:** Reuses `backend/.venv` (Python 3.13), installs Python packages only if required imports are missing, and runs `npm ci` in `frontend/` only if `node_modules` / `vite` is missing.
3. **Verifies Ollama & models:** Queries Ollama at `http://127.0.0.1:11434/api/tags` and confirms both `qwen3.5:4b` and `nomic-embed-text` are available (and checks ports `8000` and `5173` are free).
4. **Starts both servers:** Launches Uvicorn (`app.main:app` on `127.0.0.1:8000`) and Vite (`npm run dev` on port `5173`), waits for `/health` and Vite readiness, and displays:
   - **Application (Frontend):** `http://localhost:5173`
   - **API (Backend):** `http://127.0.0.1:8000`
   - **API Docs (Swagger UI):** `http://127.0.0.1:8000/docs`
5. **Graceful shutdown:** Press **`CTRL+C`** to cleanly terminate both the frontend and backend process trees without leaving orphaned processes.

---

## 15. Manual Development Setup

If you prefer running each service manually in separate terminals:

### 1. Backend Setup & Startup (`backend/`)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Optional: customize settings
.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
*(If multiple Python versions are installed, create `.venv` with Python 3.13, e.g., `$HOME/.pyenv/shims/python -m venv .venv`.)*

### 2. Frontend Setup & Startup (`frontend/`)
```bash
cd frontend
npm ci
npm run dev
```
Vite serves the UI at `http://localhost:5173` and proxies `/api` and `/health` requests to `http://127.0.0.1:8000` (configured in `vite.config.js`).

### 3. Running Tests & Production Build
```bash
# Backend unit, grounding, API, and real Ollama integration tests
cd backend
.venv/bin/pytest -v

# Frontend production build
cd frontend
npm run build
```

---

## 16. Configuration

`backend/.env.example` documents all supported environment variables loaded by `pydantic-settings` from `backend/.env` (optional—sensible defaults in `app/core/config.py` apply if `.env` is absent). Never store real secrets or machine-specific paths in tracked files.

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `Arivulagam` | Application title exposed in API metadata and `/health` |
| `APP_VERSION` | `0.1.0` | API version string |
| `API_V1_PREFIX` | `/api/v1` | URL prefix for document and chat routes |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed frontend origins |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama HTTP endpoint |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Local embedding model name |
| `OLLAMA_EMBEDDING_DIMENSIONS` | `768` | Expected embedding vector dimension |
| `OLLAMA_GENERATION_MODEL` | `qwen3.5:4b` | Local generation model name |
| `OLLAMA_TIMEOUT_SECONDS` | `60` | Timeout (seconds) for Ollama embedding requests |
| `OLLAMA_GENERATION_TIMEOUT_SECONDS` | `90` | Timeout (seconds) for Ollama chat generation |
| `OLLAMA_GENERATION_TEMPERATURE` | `0.0` | Sampling temperature for deterministic grounded output |
| `RETRIEVAL_TOP_K` | `5` | Maximum candidate chunks retrieved per question |
| `RETRIEVAL_MAX_COSINE_DISTANCE` | `0.50` | Maximum cosine distance allowed by the relevance filter |
| `MAX_FILE_SIZE_MB` | `20` | Maximum size per uploaded file (MB) |
| `MAX_FILES_PER_UPLOAD` | `10` | Maximum files accepted in a single upload batch |
| `CHUNK_SIZE_TOKENS` | `700` | Target token count per chunk |
| `CHUNK_OVERLAP_TOKENS` | `100` | Token overlap between consecutive chunks |
| `EMBEDDING_BATCH_SIZE` | `32` | Number of chunks sent per Ollama embed request |

---

## 17. Development and Verification Status

**Status as of December 11, 2026:**

- **Completed Milestones:**
  - **Phase 1:** Environment setup, PDF/DOCX/TXT ingestion, token-aware chunking, `nomic-embed-text` embeddings, ephemeral ChromaDB indexing, and session reset completed.
  - **Phase 2:** Retrieval filtering, grounded `qwen3.5:4b` generation, structured citation validation, abstention controls, `POST /api/v1/chat`, and React chatbot UI completed.
  - **One-Command Launcher:** Root-level `./start.sh` implemented.

- **Automated Test Verification:**
  - **Backend `pytest` regression suite:** **40 passed, 5 warnings** (covers document loading, chunking, embedding service, vector store, retrieval filtering, generation & citation validation, synthetic grounding scenarios, and API routes).
  - **Real local Ollama integration tests** (`tests/test_ollama_integration.py`): **Passed** against real `nomic-embed-text`, in-memory ChromaDB, and `qwen3.5:4b`.
  - **Frontend production build (`npm run build`):** **Passed** (`vite build`).

- **API & Launcher Integration Testing:**
  - **Real Qwen grounding & abstention scenarios:** Verified live against `nomic-embed-text` + `qwen3.5:4b` across supported facts, completely absent topics, related-entity missing facts, ambiguous deadlines, conflicting documents, and prompt-injection/external-knowledge attempts.
  - **Launcher (`./start.sh`):** Passed live startup verification (`/health`, `/docs`, frontend `http://localhost:5173`) and `CTRL+C` (`SIGINT`) cleanup with zero orphaned processes.

- **Independent Audit & Manual Browser Testing:**
  - **Independent Phase 2 RAG Audit:** **APPROVED WITH LIMITATIONS** (sound retrieval, citation-ID validation, and abstention; no P0/P1 defects; see limitations below).
  - **Manual Browser Smoke Test:** **PASSED** — manual browser smoke test completed after Phase 2 verification (automated browser E2E tests are not yet implemented).

---

## 18. Known Limitations

1. **No OCR for scanned PDFs:** Image-only or scanned PDFs with zero extractable text are rejected with HTTP `422`.
2. **Ephemeral session-only storage:** Uploaded documents, embeddings, and chat messages reside solely in memory and are lost on **Clear Session** or backend restart.
3. **Heuristic cosine-distance threshold:** The `0.50` threshold filters obvious off-topic noise for `nomic-embed-text` but is **not** a confidence score and does not guarantee factual relevance.
4. **Citation provenance vs. factual entailment:** Backend validation confirms that every cited ID came from retrieved evidence, **not** that every claim in the answer is logically entailed by that passage.
5. **Local 4B model constraints:** `qwen3.5:4b` may occasionally phrase answers awkwardly, reference internal `E1`/`E2` IDs in prose, or misinterpret complex passages.
6. **No guarantee against hallucinations:** RAG and citation checks reduce ungrounded answers substantially, but hallucinations cannot be eliminated completely.

---

## 19. Future Improvements

*(Possible future enhancements—none of these are implemented in the current version.)*

- Optional OCR pipeline for scanned PDFs.
- Interactive end-to-end browser test suite (e.g., Playwright).
- Lightweight claim-level entailment checks or configurable reranking for larger multi-document sessions.
- Optional persistent workspaces and saved conversation history if multi-session workflows are needed later.
