# Arivulagam RAG Architecture — Phase 1

This document describes the Phase 1 document ingestion and vector indexing pipeline implemented in `Arivulagam/backend`.

---

## 1. Document Ingestion (`app/services/document_loader.py`)

`DocumentLoader` enforces format, size, batch-count, and structural validation before any text enters the chunking stage.

- **Validation & Limits**:
  - Checks filename presence and allowed extensions (`.pdf`, `.docx`, `.txt`).
  - Rejects empty files (`0` bytes) and files exceeding `MAX_FILE_SIZE_MB` (default `20 MB`) or `MAX_FILES_PER_UPLOAD` (default `10`).
  - Computes a deterministic SHA-256 `content_hash` and `document_id` (`doc_<hash[:16]>`) for deduplication.
  - Fails fast on any invalid document in a batch so failed files are never silently skipped.
  - Never logs document contents.

- **Format-Specific Extraction**:
  - **PDF (PyMuPDF / `fitz`)**: Verifies the `%PDF-` header, opens the stream safely, iterates page by page, preserves 1-based `page_number`, tolerates blank intermediate pages, and raises a clear `422` error if zero pages have extractable text (*"Scanned-document OCR is not supported in this version"*).
  - **DOCX (`python-docx`)**: Validates ZIP archive structure, iterates body children in document order to extract both paragraphs and tables (deduplicating merged cells and formatting table rows with ` | ` delimiters), and rejects empty documents.
  - **TXT**: Rejects binary payloads (null bytes or high control-character ratio), decodes UTF-8 (including BOM) with safe fallbacks (`cp1252`, `latin-1`), normalizes line endings, and rejects whitespace-only files.

---

## 2. Text Chunking (`app/services/text_chunker.py`)

`TextChunker` splits extracted segments into manageable overlapping passages using `tiktoken` (`cl100k_base`), with a documented regex word-approximation fallback if offline BPE assets are unavailable.

- **Initial Configurable Defaults**:
  - `CHUNK_SIZE_TOKENS = 700`
  - `CHUNK_OVERLAP_TOKENS = 100`
- **Behavior**:
  - Processes each `ExtractedSegment` independently so PDF page boundaries remain tied to accurate `page_number` metadata.
  - Uses a sliding token window (`step = chunk_size_tokens - chunk_overlap_tokens`) and shifts the final window backward when a trailing slice would be smaller than `min_chunk_tokens` (`40`), avoiding tiny fragments without dropping content.
  - Skips empty or whitespace-only outputs.
  - Assigns sequential `chunk_index` values across the document and deterministic `chunk_id` identifiers (`{document_id}_chunk_{chunk_index:04d}`).

---

## 3. Embeddings (`app/services/embedding_service.py`)

`EmbeddingProvider` defines an abstract interface (`embed_texts`, `embed_query`) so the embedding backend can be swapped cleanly without changing callers.

- **`OllamaEmbeddingService`**:
  - Connects to local Ollama (`http://127.0.0.1:11434` by default) using `nomic-embed-text`.
  - Verified output dimensionality: **768 dimensions**.
  - Rejects empty lists and empty/whitespace strings before calling Ollama.
  - Processes chunks in configurable batches (`EMBEDDING_BATCH_SIZE = 32`).
  - Validates vector counts and enforces strict dimension consistency (`768`) on every returned vector.
  - Maps connection failures (`503`) and missing/invalid models (`502`) to explicit errors—never silently falling back to a different model or paid API.
  - Keeps `nomic-embed-text` cleanly separated from the Phase 2 generation model (`qwen3.5:4b`).

---

## 4. Vector Indexing (`app/services/vector_store.py`)

`SessionVectorStore` wraps `chromadb.EphemeralClient()` with a cosine-similarity collection (`hnsw:space: cosine`).

- **Session Lifecycle**:
  - Uses a unique per-instance collection name (`arivulagam_session_<id>`) in memory so no document text or embeddings are written to disk.
  - Tracks active documents by `document_id` under a thread lock.
  - Detects duplicate documents by `document_id` (derived from content hash) and skips re-indexing (`already_indexed`) rather than duplicating vectors.
  - `reset_session()` deletes the ChromaDB collection, recreates a fresh empty collection, and clears in-memory document metadata.

---

## 5. Source Metadata Representation

Every indexed vector in ChromaDB is stored alongside its chunk text and structured metadata:

| Field | Type | Description |
|---|---|---|
| `chunk_id` | `str` | Deterministic chunk identifier (`doc_<hash>_chunk_0000`) |
| `document_id` | `str` | Deterministic content-derived document ID |
| `filename` | `str` | Original uploaded filename |
| `chunk_index` | `int` | 0-based sequential chunk index within the document |
| `token_count` | `int` | Token count of the chunk |
| `has_page_number` | `bool` | `true` for PDF chunks, `false` for DOCX/TXT |
| `page_number` | `int` (optional) | 1-based PDF page number; omitted in ChromaDB and returned as `null` (`None`) for DOCX and TXT rather than inventing a page number |
