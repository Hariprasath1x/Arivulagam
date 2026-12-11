import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Database,
  FileText,
  Info,
  Loader2,
  MessageSquare,
  Send,
  Trash2,
  Upload,
} from "lucide-react";
import {
  askQuestion,
  fetchHealth,
  fetchSessionDocuments,
  resetSession,
  uploadDocuments,
} from "./api/documents";

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function App() {
  const fileInputRef = useRef(null);
  const chatEndRef = useRef(null);

  const [selectedFiles, setSelectedFiles] = useState([]);
  const [sessionDocs, setSessionDocs] = useState([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [supportedFormats, setSupportedFormats] = useState([]);
  const [health, setHealth] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [statusMessage, setStatusMessage] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [isAsking, setIsAsking] = useState(false);
  const [chatError, setChatError] = useState(null);

  const loadSessionState = useCallback(async () => {
    try {
      const [docsData, healthData] = await Promise.all([
        fetchSessionDocuments(),
        fetchHealth().catch(() => null),
      ]);
      setSessionDocs(docsData.documents || []);
      setTotalChunks(docsData.total_chunks || 0);
      setSupportedFormats(docsData.supported_formats || []);
      if (healthData) setHealth(healthData);
    } catch (err) {
      setErrorMessage(err.message || "Failed to load active session state.");
    }
  }, []);

  useEffect(() => {
    loadSessionState();
  }, [loadSessionState]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isAsking]);

  const handleFileChange = (event) => {
    const picked = Array.from(event.target.files || []);
    setSelectedFiles(picked);
    setErrorMessage(null);
    setStatusMessage(null);
  };

  const handleUpload = async (event) => {
    event.preventDefault();
    if (selectedFiles.length === 0) {
      setErrorMessage("Select one or more PDF, DOCX, or TXT files first.");
      return;
    }

    setIsUploading(true);
    setErrorMessage(null);
    setStatusMessage(null);

    try {
      const result = await uploadDocuments(selectedFiles);
      const indexedCount = result.indexed_documents.filter(
        (d) => d.indexing_status === "indexed"
      ).length;
      const skippedCount = result.indexed_documents.filter(
        (d) => d.indexing_status === "already_indexed"
      ).length;
      const chunkSum = result.indexed_documents.reduce(
        (sum, d) => sum + (d.chunk_count || 0),
        0
      );

      const parts = [];
      if (indexedCount > 0) {
        parts.push(
          `Indexed ${indexedCount} document(s) (${chunkSum} chunk(s)) into session store.`
        );
      }
      if (skippedCount > 0) {
        parts.push(
          `Skipped ${skippedCount} duplicate document(s) already in session.`
        );
      }

      setStatusMessage(parts.join(" ") || "Upload processed.");
      setSelectedFiles([]);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      await loadSessionState();
    } catch (err) {
      setErrorMessage(err.message || "Document upload failed.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleResetSession = async () => {
    setIsResetting(true);
    setErrorMessage(null);
    setStatusMessage(null);
    setChatError(null);

    try {
      const result = await resetSession();
      setMessages([]);
      setQuestion("");
      setStatusMessage(
        `Session cleared (${result.cleared_documents} document(s), ${result.cleared_chunks} chunk(s) removed).`
      );
      await loadSessionState();
    } catch (err) {
      setErrorMessage(err.message || "Failed to clear active session.");
    } finally {
      setIsResetting(false);
    }
  };

  const handleAskQuestion = async (event) => {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isAsking) return;

    const userEntry = {
      id: `user-${Date.now()}`,
      role: "user",
      text: trimmed,
    };

    setMessages((prev) => [...prev, userEntry]);
    setQuestion("");
    setChatError(null);
    setIsAsking(true);

    try {
      const result = await askQuestion(trimmed);
      const assistantEntry = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        text: result.answer,
        abstained: Boolean(result.abstained),
        sources: result.sources || [],
        retrievalCount: result.retrieval_count || 0,
        model: result.model,
        status: result.status,
      };
      setMessages((prev) => [...prev, assistantEntry]);
    } catch (err) {
      setChatError(err.message || "Failed to generate an answer.");
    } finally {
      setIsAsking(false);
    }
  };

  const hasDocuments = sessionDocs.length > 0;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-600 text-white">
              <Database className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-slate-900">
                Arivulagam
              </h1>
              <p className="text-xs text-slate-500">
                Phase 2 — Grounded Multi-Document RAG Chatbot
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-600">
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                health?.status === "ok" ? "bg-emerald-500" : "bg-amber-400"
              }`}
            />
            <span>
              {health?.status === "ok"
                ? `${health.embedding_model} · ${health.generation_model}`
                : "Connecting to backend..."}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-6 px-6 py-8">
        <div className="grid gap-6 lg:grid-cols-5">
          <div className="space-y-6 lg:col-span-2">
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h2 className="text-base font-semibold text-slate-900">
                Upload Documents
              </h2>
              <p className="mt-1 text-xs text-slate-600">
                Indexed locally with{" "}
                <code className="rounded bg-slate-100 px-1 py-0.5">
                  nomic-embed-text
                </code>{" "}
                in an ephemeral ChromaDB session.
              </p>

              <div className="mt-3 flex flex-wrap items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                <Info className="h-3.5 w-3.5 shrink-0 text-indigo-600" />
                {supportedFormats.length > 0 ? (
                  supportedFormats.map((fmt) => (
                    <span
                      key={fmt.extension}
                      className="rounded border border-slate-200 bg-white px-1.5 py-0.5 font-mono text-slate-700"
                      title={fmt.description}
                    >
                      {fmt.extension.toUpperCase()}
                    </span>
                  ))
                ) : (
                  <span className="font-mono text-slate-700">.PDF, .DOCX, .TXT</span>
                )}
                <span className="text-[11px] text-slate-500">
                  (No OCR for scanned PDFs)
                </span>
              </div>

              <form onSubmit={handleUpload} className="mt-4 space-y-3">
                <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-slate-300 bg-slate-50/70 px-4 py-6 text-center transition hover:border-indigo-400 hover:bg-indigo-50/30">
                  <Upload className="h-6 w-6 text-indigo-600" />
                  <span className="mt-2 text-xs font-medium text-slate-800">
                    Choose PDF, DOCX, or TXT files
                  </span>
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept=".pdf,.docx,.txt"
                    onChange={handleFileChange}
                    disabled={isUploading}
                    className="sr-only"
                  />
                </label>

                {selectedFiles.length > 0 && (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <p className="text-xs font-medium text-slate-700">
                      Selected ({selectedFiles.length}):
                    </p>
                    <ul className="mt-1 space-y-1 text-xs text-slate-600">
                      {selectedFiles.map((file, idx) => (
                        <li
                          key={`${file.name}-${idx}`}
                          className="flex items-center justify-between gap-2"
                        >
                          <span className="truncate font-medium text-slate-800">
                            {file.name}
                          </span>
                          <span className="shrink-0 text-slate-500">
                            {formatBytes(file.size)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <button
                  type="submit"
                  disabled={isUploading || selectedFiles.length === 0}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isUploading ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Ingesting &amp; Indexing...
                    </>
                  ) : (
                    <>
                      <Upload className="h-4 w-4" />
                      Ingest Documents
                    </>
                  )}
                </button>
              </form>

              {statusMessage && (
                <div className="mt-3 flex items-start gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2.5 text-xs text-emerald-800">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                  <span>{statusMessage}</span>
                </div>
              )}

              {errorMessage && (
                <div className="mt-3 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs text-rose-800">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  <span>{errorMessage}</span>
                </div>
              )}
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Active Session
                  </h2>
                  <p className="text-xs text-slate-500">
                    {sessionDocs.length} doc{sessionDocs.length === 1 ? "" : "s"} ·{" "}
                    {totalChunks} chunk{totalChunks === 1 ? "" : "s"}
                  </p>
                </div>

                <button
                  type="button"
                  onClick={handleResetSession}
                  disabled={
                    isResetting ||
                    isUploading ||
                    isAsking ||
                    (!hasDocuments && messages.length === 0)
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-white px-2.5 py-1.5 text-xs font-medium text-rose-700 transition hover:bg-rose-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isResetting ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Trash2 className="h-3.5 w-3.5" />
                  )}
                  Clear Session
                </button>
              </div>

              {sessionDocs.length === 0 ? (
                <div className="mt-3 rounded-lg border border-dashed border-slate-200 py-6 text-center text-xs text-slate-500">
                  No documents indexed yet.
                </div>
              ) : (
                <ul className="mt-3 divide-y divide-slate-100 text-xs">
                  {sessionDocs.map((doc) => (
                    <li
                      key={doc.document_id}
                      className="flex items-center justify-between gap-2 py-2"
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <FileText className="h-4 w-4 shrink-0 text-indigo-500" />
                        <div className="min-w-0">
                          <p className="truncate font-medium text-slate-900">
                            {doc.filename}
                          </p>
                          <p className="text-[11px] text-slate-500">
                            {doc.format.toUpperCase()}
                            {doc.page_count != null
                              ? ` · ${doc.page_count} page(s)`
                              : ""}
                            {` · ${doc.chunk_count} chunk(s)`}
                          </p>
                        </div>
                      </div>
                      <span className="shrink-0 text-slate-400">
                        {formatBytes(doc.file_size_bytes)}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>

          <section className="flex min-h-[540px] flex-col rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-3">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
              <div className="flex items-center gap-2">
                <MessageSquare className="h-4 w-4 text-indigo-600" />
                <h2 className="text-base font-semibold text-slate-900">
                  Ask About Uploaded Documents
                </h2>
              </div>
              <span className="text-xs text-slate-500">
                Grounded via {health?.generation_model || "qwen3.5:4b"}
              </span>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-5">
              {!hasDocuments && messages.length === 0 ? (
                <div className="flex h-full flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 p-8 text-center">
                  <BookOpen className="h-8 w-8 text-slate-300" />
                  <p className="mt-3 text-sm font-medium text-slate-700">
                    Upload documents to start asking questions
                  </p>
                  <p className="mt-1 max-w-sm text-xs text-slate-500">
                    Arivulagam answers strictly from retrieved passages in your
                    current session and abstains when evidence is missing.
                  </p>
                </div>
              ) : messages.length === 0 ? (
                <div className="flex h-full flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 p-8 text-center">
                  <MessageSquare className="h-8 w-8 text-indigo-300" />
                  <p className="mt-3 text-sm font-medium text-slate-700">
                    {sessionDocs.length} document
                    {sessionDocs.length === 1 ? "" : "s"} ready for questions
                  </p>
                  <p className="mt-1 max-w-sm text-xs text-slate-500">
                    Ask a natural-language question below to retrieve evidence and
                    view source citations.
                  </p>
                </div>
              ) : (
                messages.map((msg) =>
                  msg.role === "user" ? (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[85%] rounded-xl bg-indigo-600 px-4 py-2.5 text-sm text-white">
                        {msg.text}
                      </div>
                    </div>
                  ) : (
                    <div key={msg.id} className="space-y-2.5">
                      <div
                        className={`rounded-xl border px-4 py-3 text-sm ${
                          msg.abstained
                            ? "border-amber-200 bg-amber-50/70 text-slate-800"
                            : "border-slate-200 bg-slate-50 text-slate-800"
                        }`}
                      >
                        <div className="mb-1.5 flex items-center justify-between gap-2">
                          {msg.abstained ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-800">
                              <AlertTriangle className="h-3 w-3" />
                              Insufficient Evidence · Abstained
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-medium text-emerald-800">
                              <CheckCircle2 className="h-3 w-3" />
                              Grounded Answer
                            </span>
                          )}
                          <span className="text-[11px] text-slate-400">
                            {msg.retrievalCount} passage
                            {msg.retrievalCount === 1 ? "" : "s"} retrieved
                          </span>
                        </div>

                        <p className="whitespace-pre-wrap leading-relaxed">
                          {msg.text}
                        </p>

                        {msg.sources && msg.sources.length > 0 && (
                          <div className="mt-3 border-t border-slate-200/80 pt-2.5">
                            <p className="text-xs font-semibold text-slate-700">
                              Supporting Sources ({msg.sources.length})
                            </p>
                            <div className="mt-2 space-y-2">
                              {msg.sources.map((src) => (
                                <details
                                  key={src.chunk_id}
                                  className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs"
                                >
                                  <summary className="flex cursor-pointer items-center justify-between gap-2 font-medium text-slate-800">
                                    <span className="flex items-center gap-1.5 truncate">
                                      <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
                                      <span className="truncate">
                                        {src.filename}
                                      </span>
                                    </span>
                                    <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600">
                                      {src.page_number != null
                                        ? `Page ${src.page_number}`
                                        : "Page unavailable"}
                                    </span>
                                  </summary>
                                  <p className="mt-2 border-t border-slate-100 pt-2 text-[11px] leading-relaxed text-slate-600">
                                    {src.excerpt}
                                  </p>
                                  <p className="mt-1 font-mono text-[10px] text-slate-400">
                                    Chunk: {src.chunk_id}
                                  </p>
                                </details>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  )
                )
              )}

              {isAsking && (
                <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-600">
                  <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
                  <span>
                    Retrieving relevant passages and generating grounded answer...
                  </span>
                </div>
              )}

              {chatError && (
                <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  <span>{chatError}</span>
                </div>
              )}

              <div ref={chatEndRef} />
            </div>

            <form
              onSubmit={handleAskQuestion}
              className="border-t border-slate-200 p-4"
            >
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder={
                    hasDocuments
                      ? "Ask a question about your uploaded documents..."
                      : "Upload at least one document first..."
                  }
                  disabled={isAsking}
                  className="flex-1 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none disabled:bg-slate-100"
                />
                <button
                  type="submit"
                  disabled={isAsking || !question.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isAsking ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Send className="h-4 w-4" />
                  )}
                  Send
                </button>
              </div>
            </form>
          </section>
        </div>
      </main>
    </div>
  );
}
