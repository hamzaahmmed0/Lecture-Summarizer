// Thin wrappers around the FastAPI endpoints (contract: CLAUDE.md, "UI" section).

async function call(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error(
      "Can't reach the server. Is the backend running (uvicorn api.server:app)?",
    );
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body.detail === "string" ? body.detail : null;
    throw new Error(detail || `The server returned an error (${res.status}).`);
  }
  return body;
}

export const health = () => call("/api/health");

export function processLecture({ source, url, text, file }) {
  const form = new FormData();
  form.append("source", source);
  if (source === "youtube") form.append("url", url);
  if (source === "text") form.append("text", text);
  if (source === "file" && file) form.append("file", file);
  return call("/api/lecture", { method: "POST", body: form });
}

export const ask = (lectureId, question) =>
  call("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lecture_id: lectureId, question }),
  });
