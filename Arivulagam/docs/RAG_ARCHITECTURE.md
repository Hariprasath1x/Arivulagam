# Arivulagam RAG Architecture — Phase 1 & Phase 2

This document describes the complete local Retrieval-Augmented Generation (RAG) pipeline implemented in `Arivulagam/backend`, covering ingestion, retrieval, grounded Qwen generation, citation validation, and abstention.

---

## Pipeline Overview

### 1. Document Extraction (`app/services/document_loader.py`)
- Validates file extensions (`.pdf`, `.docx`, `.txt`), content headers/archives, batch count (`MAX_FILES_PER_UPLOAD=10`), and file size (`MAX_FILE_SIZE_MB=20`).
- **PDF (PyMuPDF)**: Extracts text page by page, preserves 1-based `page_number`, tolerates blank pages, and rejects zero-text PDFs (*"Scanned-document OCR is not supported in this version"*).
- **DOCX (`python-docx`)**: Extracts body paragraphs and tables in document order (`page_number=None`).
- **TXT**: Rejects binary payloads, decodes UTF-8 (with BOM) and CP1252/Latin-1 safely (`page_number=None`), and rejects empty files.
- **Hallucination control**: Never logs or invents missing document content; rejects corrupted or unreadable files upfront.

### 2. Chunking (`app/services/text_chunker.py`)
- Uses `tiktoken` (`cl100k_base`, with a regex fallback) targeting `CHUNK_SIZE_TOKENS=700` and `CHUNK_OVERLAP_TOKENS=100`.
- Processes each extracted segment independently so PDF chunks retain exact 1-based `page_number` metadata while DOCX/TXT retain `page_number=None`.
- Shifts trailing windows cleanly to avoid tiny fragments and assigns deterministic `chunk_id` values (`{document_id}_chunk_{chunk_index:04d}`).
- **Hallucination control**: Overlap preserves cross-boundary context so answers spanning chunk boundaries are not truncated.

### 3. Embedding (`app/services/embedding_service.py`)
- `OllamaEmbeddingService` implements `EmbeddingProvider` using local `nomic-embed-text` (`768` dimensions) in bounded batches (`32`).
- Rejects empty inputs, verifies output dimensionality (`768`), and raises explicit `503`/`502` errors if Ollama or the model is unavailable.

### 4. ChromaDB Indexing (`app/services/vector_store.py`)
- `SessionVectorStore` uses an ephemeral in-memory `chromadb.EphemeralClient()` collection configured with `hnsw:space: cosine`.
- Deduplicates documents by content-derived `document_id` and supports full session reset (`DELETE /api/v1/documents/session`) by deleting and recreating the collection.
- Missing page metadata is stored explicitly as `has_page_number: False` and exposed as `null` (`None`) rather than inventing fake page numbers.

### 5. Query Embedding (`app/services/retriever.py`)
- Validates non-empty questions and short-circuits with `empty_collection=True` when no documents are indexed.
- Embeds the user's question with the exact same `nomic-embed-text` model used for document chunks.

### 6. Similarity Retrieval (`app/services/retriever.py`)
- Queries `SessionVectorStore` for the top `RETRIEVAL_TOP_K` (`5`) nearest chunks in cosine distance (`distance = 1 - cosine_similarity`; lower indicates greater similarity).

### 7. Relevance Filtering (`app/services/retriever.py`)
- Drops empty matches and filters candidates with `distance <= RETRIEVAL_MAX_COSINE_DISTANCE` (default `0.50`).
- **Empirical Evaluation & Threshold Limitations**:
  - Measured on `nomic-embed-text` with synthetic passages: direct factual matches scored `0.18–0.43`, while unrelated topics scored `0.63–0.78` and same-domain unanswerable questions scored `0.52–0.56`.
  - A threshold of `0.50` is **not** a probability of correctness; it serves as a first-pass noise filter. Same-domain unanswerable questions can still pass this filter and are handled by Qwen's abstention layer below.

### 8. Context Construction (`app/services/generation_service.py`)
- Wraps each filtered chunk in explicit delimiters with an alias (`E1`, `E2`, ...), `chunk_id`, `filename`, and `page` (`unavailable` when `None`):
  ```xml
  <document_evidence id="E1" chunk_id="doc_..._chunk_0000" filename="report.pdf" page="2">
  ...
  </document_evidence>
  ```
- **Hallucination control**: Delimiters separate untrusted document text from system instructions to defend against prompt injection embedded inside uploaded files.

### 9. Qwen Generation (`app/services/generation_service.py`)
- Calls local `qwen3.5:4b` via `ollama.Client.chat` with `temperature=0.0`, `think=False`, and JSON schema enforcement (`LLMGroundedPayload`: `answer`, `citation_ids`, `abstained`).
- System prompt enforces grounding-only rules: no external knowledge, explicit conflict explanation across documents, honest abstention when evidence is missing, and ignoring document-embedded instructions.
- Sequential execution (`embed_query` → `ChromaDB` → `qwen3.5:4b`) avoids running embedding and generation models concurrently on 16 GB RAM.

### 10. Citation Validation (`app/services/generation_service.py`)
- Maps model-returned `citation_ids` (`E1`, `E2`, or exact `chunk_id`) strictly against the backend's supplied `RetrievedChunk` map.
- Discards any invalid, misspelled, or hallucinated IDs.
- Never uses model-generated filenames or page numbers; all `SourceCitation` fields (`filename`, `page_number`, `chunk_id`, `document_id`, `excerpt`) come exclusively from backend metadata.

### 11. Abstention (`app/services/retriever.py`, `app/services/generation_service.py`, `app/api/routes/chat.py`)
Arivulagam abstains (`abstained: true`, `sources: []`) across four defensive layers:
1. **Empty session** (`abstained_no_documents`): No documents uploaded yet.
2. **Relevance filtering** (`abstained_insufficient_evidence`): No chunks meet `cosine_distance <= 0.50`.
3. **Model abstention** (`abstained_by_model`): Qwen sets `abstained: true` because retrieved passages lack the requested fact.
4. **Validation fallback** (`abstained_malformed_output` / `abstained_unverified_citations`): If Qwen emits malformed/empty output or claims an answer without any valid citation ID, the service retries once with a corrective prompt and forces safe abstention if still unverified.

---

## Honest Limitations
- RAG substantially reduces ungrounded claims by constraining context and verifying citations, but **cannot eliminate hallucinations completely** (a small 4B model may still misread nuanced phrasing within a cited chunk).
- No reranker is used in Phase 2; retrieval relies solely on `nomic-embed-text` cosine distance (`top_k=5`).
- Single-session in-memory storage means resetting or restarting clears all documents and conversation state.
