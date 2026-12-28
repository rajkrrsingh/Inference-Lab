// The ONLY module that builds requests. Modal credentials travel exclusively in headers,
// never in URLs, bodies, cookies or storage.
export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const credHeaders = (c) => ({
  "X-Modal-Token-Id": c.id,
  "X-Modal-Token-Secret": c.secret,
});

async function toError(res) {
  let message = `Request failed (${res.status}).`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (res.status === 422) message = "The request was rejected as invalid.";
  } catch {
    /* non-JSON error body: keep the generic message */
  }
  return new ApiError(res.status, message);
}

async function json(res) {
  if (!res.ok) throw await toError(res);
  return res.json();
}

export const getPersonas = () => fetch("/api/personas").then(json);
export const getOptions = () => fetch("/api/options").then(json);

// `config` = engine, model, GPU and whitelisted engine parameters. Contains no secrets.
export const startGpu = (creds, config) =>
  fetch("/api/gpu/start", {
    method: "POST",
    headers: { ...credHeaders(creds), "Content-Type": "application/json" },
    body: JSON.stringify(config),
  }).then(json);

export function gpuStatus(creds, sandboxKey, { launchId, sandboxId, engine }) {
  const q = new URLSearchParams(); // only opaque ids go in the URL, never credentials
  if (launchId) q.set("launch_id", launchId);
  if (sandboxId) q.set("sandbox_id", sandboxId);
  if (engine) q.set("engine", engine);
  return fetch(`/api/gpu/status?${q}`, {
    headers: { ...credHeaders(creds), "X-Sandbox-Key": sandboxKey },
  }).then(json);
}

export const stopGpu = (creds, { launchId, sandboxId }) =>
  fetch("/api/gpu/stop", {
    method: "POST",
    headers: { ...credHeaders(creds), "Content-Type": "application/json" },
    body: JSON.stringify({ launch_id: launchId ?? null, sandbox_id: sandboxId ?? null }),
  }).then(json);

// Returns the raw Response so the caller can read the SSE body incrementally.
export async function openChat(creds, sandboxKey, body, signal) {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: {
      ...credHeaders(creds),
      "X-Sandbox-Key": sandboxKey,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw await toError(res);
  return res;
}
