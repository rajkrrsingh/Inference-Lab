import { getPersonas } from "./api.js";
import { createChat } from "./chat.js";
import { el } from "./dom.js";
import { createGpu } from "./gpu.js";
import { clearCredentials, loadCredentials, saveCredentials } from "./storage.js";

const $ = (id) => document.getElementById(id);
const IDLE_SECONDS = 300; // must match idle_timeout on the sandbox

const ui = {
  id: $("token-id"), secret: $("token-secret"), remember: $("remember"),
  rememberHint: $("remember-hint"), start: $("start"), stop: $("stop"),
  badge: $("gpu-badge"), idle: $("idle"), msg: $("gpu-msg"),
  persona: $("persona"), personaDesc: $("persona-desc"), newChat: $("new-chat"),
  form: $("composer"), input: $("input"), send: $("send"), cancel: $("cancel"),
};

const chat = createChat($("log"));
let gpuView = { state: "stopped" };
let idleDeadline = 0;
let idleTimer = null;
let abort = null;
let personas = [];

const LABELS = {
  stopped: "Stopped", starting: "Starting…", ready: "Ready",
  failed: "Failed", terminated: "Stopped (idle)", stopping: "Stopping…",
};

// ---- GPU state -> UI -------------------------------------------------------------------
const gpu = createGpu((view) => {
  const previous = gpuView.state;
  gpuView = view;
  ui.badge.textContent = LABELS[view.state];
  ui.badge.className = `badge ${view.state}`;
  ui.msg.textContent = view.error ?? "";
  const busy = view.state === "starting" || view.state === "stopping";
  ui.start.disabled = busy || view.state === "ready";
  ui.stop.disabled = !(view.state === "starting" || view.state === "ready" || view.state === "failed");
  if (view.state === "ready" && previous !== "ready") resetIdle();
  if (view.state !== "ready") stopIdle();
  if (view.state === "stopped") ui.secret.value = remembered() ? ui.secret.value : "";
  syncComposer();
});

function syncComposer() {
  const ready = gpuView.state === "ready";
  const sending = abort !== null;
  ui.input.disabled = !ready || sending;
  ui.send.disabled = !ready || sending;
  ui.send.hidden = sending;
  ui.cancel.hidden = !sending;
  ui.input.placeholder = ready
    ? "Ask about an order or a product…"
    : "Start the GPU and wait for Ready…";
}

// ---- idle countdown (mirrors the sandbox's idle_timeout) -------------------------------
function renderIdle() {
  const left = Math.max(0, Math.round((idleDeadline - Date.now()) / 1000));
  const mm = String(Math.floor(left / 60)).padStart(2, "0");
  const ss = String(left % 60).padStart(2, "0");
  ui.idle.textContent = left > 0 ? `idle stop in ${mm}:${ss}` : "idle window elapsed";
  if (left === 0) {
    stopIdle(false);
    gpu.refresh(); // learn whether Modal already shut the sandbox down
  }
}
function resetIdle() {
  idleDeadline = Date.now() + IDLE_SECONDS * 1000;
  ui.idle.hidden = false;
  clearInterval(idleTimer);
  idleTimer = setInterval(renderIdle, 1000);
  renderIdle();
}
function stopIdle(hide = true) {
  clearInterval(idleTimer);
  idleTimer = null;
  if (hide) ui.idle.hidden = true;
}

// ---- credentials -----------------------------------------------------------------------
const remembered = () => ui.remember.checked;
const readCreds = () => ({ id: ui.id.value.trim(), secret: ui.secret.value.trim() });

const saved = loadCredentials();
if (saved) {
  ui.id.value = saved.id;
  ui.secret.value = saved.secret;
  ui.remember.checked = true;
  ui.rememberHint.hidden = false;
}
ui.remember.addEventListener("change", () => {
  ui.rememberHint.hidden = !remembered();
  if (!remembered()) clearCredentials(); // unticking wipes the stored token immediately
});

ui.start.addEventListener("click", () => {
  const creds = readCreds();
  if (!creds.id || !creds.secret) {
    ui.msg.textContent = "Enter both the Modal token ID and secret.";
    return;
  }
  if (remembered()) saveCredentials(creds);
  gpu.start(creds);
});

ui.stop.addEventListener("click", () => {
  abort?.abort();
  gpu.stop();
});

// ---- personas --------------------------------------------------------------------------
function showPersonaDesc() {
  const p = personas.find((x) => x.id === ui.persona.value);
  ui.personaDesc.textContent = p ? p.description : "";
}
ui.persona.addEventListener("change", showPersonaDesc);

getPersonas()
  .then((list) => {
    personas = list;
    for (const p of list) {
      ui.persona.append(el("option", {
        text: p.experimental ? `${p.label} (experimental)` : p.label,
        attrs: { value: p.id },
      }));
    }
    showPersonaDesc();
  })
  .catch(() => { ui.personaDesc.textContent = "Could not load personas. Reload the page."; });

// ---- chat ------------------------------------------------------------------------------
ui.newChat.addEventListener("click", () => { abort?.abort(); chat.reset(); });

ui.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    ui.form.requestSubmit();
  }
});
ui.cancel.addEventListener("click", () => abort?.abort());

ui.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = ui.input.value.trim();
  if (!text || gpuView.state !== "ready" || abort) return;
  ui.input.value = "";
  abort = new AbortController();
  syncComposer();
  resetIdle(); // activity: restart the countdown
  try {
    await chat.send(text, {
      creds: gpuView.creds, sandboxKey: gpuView.key,
      sandboxId: gpuView.sandboxId, model: ui.persona.value,
    }, abort.signal);
  } finally {
    abort = null;
    if (gpuView.state === "ready") resetIdle();
    syncComposer();
    ui.input.focus();
  }
});

syncComposer();
