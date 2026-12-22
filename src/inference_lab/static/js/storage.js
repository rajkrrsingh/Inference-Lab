// The ONLY module that touches localStorage. The token is stored only if the user ticked
// "Remember", under one key, and removed as soon as they untick it.
const KEY = "inference_lab.modal";

export function loadCredentials() {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const { id, secret } = JSON.parse(raw);
    return typeof id === "string" && typeof secret === "string" ? { id, secret } : null;
  } catch {
    return null;
  }
}

export function saveCredentials({ id, secret }) {
  localStorage.setItem(KEY, JSON.stringify({ id, secret }));
}

export function clearCredentials() {
  localStorage.removeItem(KEY);
}
