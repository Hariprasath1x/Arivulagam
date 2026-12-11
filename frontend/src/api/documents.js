const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function parseJsonResponse(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail =
      typeof payload.detail === "string"
        ? payload.detail
        : `Request failed with status ${response.status}`;
    throw new Error(detail);
  }
  return payload;
}

export async function fetchHealth() {
  const response = await fetch(`${API_BASE}/health`);
  return parseJsonResponse(response);
}

export async function fetchSessionDocuments() {
  const response = await fetch(`${API_BASE}/api/v1/documents`);
  return parseJsonResponse(response);
}

export async function uploadDocuments(files) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const response = await fetch(`${API_BASE}/api/v1/documents/upload`, {
    method: "POST",
    body: formData,
  });
  return parseJsonResponse(response);
}

export async function resetSession() {
  const response = await fetch(`${API_BASE}/api/v1/documents/session`, {
    method: "DELETE",
  });
  return parseJsonResponse(response);
}

export async function askQuestion(question) {
  const response = await fetch(`${API_BASE}/api/v1/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ question }),
  });
  return parseJsonResponse(response);
}
