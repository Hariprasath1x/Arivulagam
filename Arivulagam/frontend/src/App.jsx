import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileText,
  Info,
  Loader2,
  Trash2,
  Upload,
} from "lucide-react";
import {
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
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [sessionDocs, setSessionDocs] = useState([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [supportedFormats, setSupportedFormats] = useState([]);
  const [health, setHealth] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [statusMessage, setStatusMessage] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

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

    try {
      const result = await resetSession();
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

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-4xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-600 text-white">
              <Database className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-slate-900">
                Arivulagam
              </h1>
              <p className="text-xs text-slate-500">
                Phase 1 — Multi-Document Ingestion &amp; Vector Indexing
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
                ? `Backend Ready · ${health.embedding_model}`
                : "Connecting to backend..."}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-4xl space-y-6 px-6 py-8">
        <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h2 className="text-base font-semibold text-slate-900">
            Upload Documents to Session
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Documents are extracted, chunked (~700 tokens), embedded locally with{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
              nomic-embed-text
            </code>
            , and indexed in a temporary in-memory ChromaDB session.
          </p>

          <div className="mt-4 flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
            <Info className="h-4 w-4 shrink-0 text-indigo-600" />
            <span className="font-medium text-slate-700">Supported formats:</span>
            {supportedFormats.length > 0 ? (
              supportedFormats.map((fmt) => (
                <span
                  key={fmt.extension}
                  className="rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-slate-700"
                  title={fmt.description}
                >
                  {fmt.extension.toUpperCase()}
                </span>
              ))
            ) : (
              <span className="font-mono text-slate-700">.PDF, .DOCX, .TXT</span>
            )}
            <span className="text-slate-500">
              (Text-based PDFs only; OCR not supported)
            </span>
          </div>

          <form onSubmit={handleUpload} className="mt-5 space-y-4">
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-slate-300 bg-slate-50/70 px-6 py-8 text-center transition hover:border-indigo-400 hover:bg-indigo-50/30">
              <Upload className="h-7 w-7 text-indigo-600" />
              <span className="mt-2 text-sm font-medium text-slate-800">
                Choose one or more files to upload
              </span>
              <span className="mt-1 text-xs text-slate-500">
                Select multiple PDF, DOCX, or TXT files in a single batch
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
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-xs font-medium text-slate-700">
                  Selected ({selectedFiles.length} file
                  {selectedFiles.length === 1 ? "" : "s"}):
                </p>
                <ul className="mt-1.5 space-y-1 text-xs text-slate-600">
                  {selectedFiles.map((file, idx) => (
                    <li
                      key={`${file.name}-${idx}`}
                      className="flex items-center justify-between"
                    >
                      <span className="truncate font-medium text-slate-800">
                        {file.name}
                      </span>
                      <span className="ml-4 shrink-0 text-slate-500">
                        {formatBytes(file.size)}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="flex items-center justify-end gap-3">
              <button
                type="submit"
                disabled={isUploading || selectedFiles.length === 0}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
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
            </div>
          </form>

          {statusMessage && (
            <div className="mt-4 flex items-start gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              <span>{statusMessage}</span>
            </div>
          )}

          {errorMessage && (
            <div className="mt-4 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <span>{errorMessage}</span>
            </div>
          )}
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Active Session Index
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                {sessionDocs.length} document{sessionDocs.length === 1 ? "" : "s"} ·{" "}
                {totalChunks} indexed chunk{totalChunks === 1 ? "" : "s"} (ephemeral
                in-memory session)
              </p>
            </div>

            <button
              type="button"
              onClick={handleResetSession}
              disabled={isResetting || isUploading || sessionDocs.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 transition hover:bg-rose-50 disabled:cursor-not-allowed disabled:opacity-50"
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
            <div className="mt-4 rounded-lg border border-dashed border-slate-200 py-8 text-center text-sm text-slate-500">
              No documents indexed in the current session yet.
            </div>
          ) : (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                    <th className="pb-2 pr-4">Document</th>
                    <th className="pb-2 pr-4">Format</th>
                    <th className="pb-2 pr-4">Pages</th>
                    <th className="pb-2 pr-4">Words</th>
                    <th className="pb-2 pr-4">Chunks</th>
                    <th className="pb-2">Size</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sessionDocs.map((doc) => (
                    <tr key={doc.document_id} className="text-slate-700">
                      <td className="py-2.5 pr-4 font-medium text-slate-900">
                        <div className="flex items-center gap-2">
                          <FileText className="h-4 w-4 shrink-0 text-indigo-500" />
                          <span className="truncate">{doc.filename}</span>
                        </div>
                      </td>
                      <td className="py-2.5 pr-4 uppercase text-xs font-mono text-slate-600">
                        {doc.format}
                      </td>
                      <td className="py-2.5 pr-4 text-slate-600">
                        {doc.page_count ?? "—"}
                      </td>
                      <td className="py-2.5 pr-4 text-slate-600">
                        {doc.word_count.toLocaleString()}
                      </td>
                      <td className="py-2.5 pr-4 font-medium text-indigo-700">
                        {doc.chunk_count}
                      </td>
                      <td className="py-2.5 text-slate-500">
                        {formatBytes(doc.file_size_bytes)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
