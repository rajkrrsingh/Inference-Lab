import { getOptions, getPersonas } from "./api.js";
import { createChat } from "./chat.js";
import { el } from "./dom.js";
import { createGpu } from "./gpu.js";
import { createRuns } from "./runs.js";
import { createSetup } from "./setup.js";
import { clearCredentials, loadCredentials, saveCredentials } from "./storage.js";

const $ = (id) => document.getElementById(id);
// Fallback only: the real value comes from /api/options and matches the sandbox's idle_timeout.
let IDLE_SECONDS = 1800;

const ui = {
  id: $("token-id"), secret: $("token-secret"), remember: $("remember"),
  rememberHint: $("remember-hint"), start: $("start"), stop: $("stop"),
  badge: $("gpu-badge"), idle: $("idle"), msg: $("gpu-msg"), idleMinutes: $("idle-minutes"),
  settingsChanged: $("settings-changed"),
  persona: $("persona"), personaDesc: $("persona-desc"), newChat: $("new-chat"),
  tools: $("opt-tools"), json: $("opt-json"), temp: $("opt-temp"), tempValue: $("opt-temp-value"),
  form: $("composer"), input: $("input"), send: $("send"), cancel: $("cancel"),
  runsCsv: $("runs-csv"), runsClear: $("runs-clear"),
};

const chat = createChat($("log"));
let gpuView = { state: "stopped" };
let idleDeadline = 0;
let idleTimer = null;
let abort = null;
let personas = [];
let setup = null; // built once /api/options has loaded

const LABELS = {
  stopped: "Stopped", starting: "Starting…", ready: "Ready",
  failed: "Failed", terminated: "Stopped (idle)", stopping: "Stopping…",
};
const PHASES = {
  creating: "Creating the sandbox (a first start pulls the engine image, several minutes)…",
  loading: "Server starting: downloading and loading the model…",
  ready: "Ready.",
};

const runs = createRuns($("runs-body"), $("runs-empty"), (prompt) => {
  if (abort) return; // a reply is still streaming
  chat.reset();
  submit(prompt);
});

// ---- GPU state -> UI -------------------------------------------------------------------
let startNotice = null; // the chat line that shows start progress while a message waits

const gpu = createGpu((view) => {
  const previous = gpuView.state;
  gpuView = view;
  ui.badge.textContent = LABELS[view.state];
  ui.badge.className = `badge ${view.state}`;
  ui.msg.textContent = view.error ?? (view.state === "starting" ? PHASES[view.phase] ?? "" : "");
  if (startNotice && view.state === "starting") startNotice.textContent = PHASES[view.phase] ?? "Starting…";
  const busy = view.state === "starting" || view.state === "stopping";
  ui.start.disabled = busy || view.state === "ready";
  ui.stop.disabled = !(view.state === "starting" || view.state === "ready" || view.state === "failed");
  if (view.state === "ready" && previous !== "ready") resetIdle();
  if (view.state !== "ready") stopIdle();
  if (view.state === "stopped") ui.secret.value = remembered() ? ui.secret.value : "";
  syncSettingsBanner();
  syncComposer();
});

function syncComposer() {
  const sending = abort !== null;
  ui.input.disabled = sending || !setup;
  ui.send.disabled = sending || !setup;
  ui.send.hidden = sending;
  ui.cancel.hidden = !sending;
  ui.input.placeholder = gpuView.state === "ready"
    ? "Ask about an order or a product…"
    : "Ask something: the GPU starts on your first message…";
}

function syncSettingsBanner() {
  const running = gpuView.state === "starting" || gpuView.state === "ready";
  const config = setup?.config();
  ui.settingsChanged.hidden = !(running && config && !gpu.matches(config));
}

// ---- idle countdown: the browser stops the GPU itself; Modal's idle_timeout is the backstop
function renderIdle() {
  const left = Math.max(0, Math.round((idleDeadline - Date.now()) / 1000));
  const mm = String(Math.floor(left / 60)).padStart(2, "0");
  const ss = String(left % 60).padStart(2, "0");
  const cost = setup?.gpuInfo(gpuView.config?.gpu)?.usd_per_hour;
  ui.idle.textContent = `idle stop in ${mm}:${ss}` + (cost ? ` · ~$${cost.toFixed(2)}/h` : "");
  if (left === 0) {
    stopIdle();
    abort?.abort();
    gpu.stop(`Stopped after ${Math.round(IDLE_SECONDS / 60)} minutes without activity.`);
  }
}
function resetIdle() {
  idleDeadline = Date.now() + IDLE_SECONDS * 1000;
  ui.idle.hidden = false;
  clearInterval(idleTimer);
  idleTimer = setInterval(renderIdle, 1000);
  renderIdle();
}
function stopIdle() {
  clearInterval(idleTimer);
  idleTimer = null;
  ui.idle.hidden = true;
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

/** Credentials + config ready to launch, or null after telling the visitor what is missing. */
function launchInputs() {
  const creds = readCreds();
  if (!creds.id || !creds.secret) {
    ui.msg.textContent = "Enter both the Modal token ID and secret.";
    ui.id.focus();
    return null;
  }
  const config = setup?.config();
  if (!config) {
    ui.msg.textContent = "Enter a valid Hugging Face model id (owner/name).";
    return null;
  }
  if (remembered()) saveCredentials(creds);
  return { creds, config };
}

ui.start.addEventListener("click", () => {
  const inputs = launchInputs();
  if (inputs) gpu.ensureReady(inputs.creds, inputs.config).catch(() => {});
});

ui.stop.addEventListener("click", () => {
  abort?.abort();
  gpu.stop();
});

// ---- personas and chat settings ----------------------------------------------------------
function syncPersonas() {
  const lora = setup?.hasLora() ?? true;
  for (const option of ui.persona.options) {
    const p = personas.find((x) => x.id === option.value);
    option.disabled = Boolean(p?.requires_lora && !lora);
  }
  if (ui.persona.selectedOptions[0]?.disabled) {
    ui.persona.value = "base";
    applyPersonaDefaults();
  }
  showPersonaDesc();
}
function showPersonaDesc() {
  const p = personas.find((x) => x.id === ui.persona.value);
  ui.personaDesc.textContent = p ? p.description : "";
}
function applyPersonaDefaults() {
  const p = personas.find((x) => x.id === ui.persona.value);
  if (p) setTemperature(p.temperature);
}
function setTemperature(value) {
  ui.temp.value = String(value);
  ui.tempValue.textContent = Number(value).toFixed(1);
}
ui.persona.addEventListener("change", () => { applyPersonaDefaults(); showPersonaDesc(); });
ui.temp.addEventListener("input", () => setTemperature(ui.temp.value));

const chatSettings = () => ({
  tools: ui.tools.checked,
  json_output: ui.json.checked,
  temperature: Number(ui.temp.value),
});

getPersonas()
  .then((list) => {
    personas = list;
    for (const p of list) {
      ui.persona.append(el("option", {
        text: p.experimental ? `${p.label} (experimental)` : p.label,
        attrs: { value: p.id },
      }));
    }
    applyPersonaDefaults();
    syncPersonas();
  })
  .catch(() => { ui.personaDesc.textContent = "Could not load personas. Reload the page."; });

getOptions()
  .then((options) => {
    IDLE_SECONDS = options.idle_timeout_seconds;
    ui.idleMinutes.textContent = String(Math.round(IDLE_SECONDS / 60));
    setup = createSetup(options, () => { syncPersonas(); syncSettingsBanner(); });
    syncPersonas();
    syncComposer();
  })
  .catch(() => { ui.msg.textContent = "Could not load the engine options. Reload the page."; });

// ---- chat ------------------------------------------------------------------------------
ui.newChat.addEventListener("click", () => { abort?.abort(); chat.reset(); });

ui.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    ui.form.requestSubmit();
  }
});
ui.cancel.addEventListener("click", () => abort?.abort());

const aborted = (signal) => new Promise((_, reject) => {
  signal.addEventListener("abort", () => reject(new DOMException("cancelled", "AbortError")));
});

async function submit(text) {
  if (!text || abort || !setup) return;
  const inputs = launchInputs();
  if (!inputs) return;
  abort = new AbortController();
  const signal = abort.signal;
  syncComposer();
  chat.showUser(text);
  try {
    // Lazy start: the first message (or a message after a settings change) brings up the GPU.
    if (!(gpuView.state === "ready" && gpu.matches(inputs.config))) {
      startNotice = chat.notice(PHASES.creating);
      try {
        await Promise.race([gpu.ensureReady(inputs.creds, inputs.config), aborted(signal)]);
        startNotice.textContent = `${inputs.config.engine === "sglang" ? "SGLang" : "vLLM"} is ready on ${inputs.config.gpu}.`;
      } catch (e) {
        startNotice.textContent = signal.aborted
          ? "Cancelled. The GPU keeps starting; send again to use it, or press Stop GPU."
          : `The GPU did not start: ${e.message}`;
        startNotice.classList.add("error");
        return;
      } finally {
        startNotice = null;
      }
    }
    resetIdle(); // activity: restart the countdown
    const metrics = await chat.send(text, {
      creds: gpuView.creds, sandboxKey: gpuView.key, sandboxId: gpuView.sandboxId,
      persona: ui.persona.value, config: gpuView.config,
      contextLen: setup.contextLen(gpuView.config), settings: chatSettings(),
    }, signal);
    if (metrics) runs.add(text, metrics);
  } finally {
    abort = null;
    if (gpuView.state === "ready") resetIdle();
    syncComposer();
    ui.input.focus();
  }
}

ui.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = ui.input.value.trim();
  if (!text || abort) return;
  ui.input.value = "";
  submit(text);
});

// ---- runs table ----------------------------------------------------------------------
ui.runsClear.addEventListener("click", () => runs.clear());
ui.runsCsv.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(runs.csv());
    ui.runsCsv.textContent = "Copied";
  } catch {
    ui.runsCsv.textContent = "Copy failed";
  }
  setTimeout(() => { ui.runsCsv.textContent = "Copy as CSV"; }, 1500);
});

syncComposer();
