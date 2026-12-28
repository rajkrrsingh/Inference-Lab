import { el } from "./dom.js";

const CUSTOM = "__custom__";
const $ = (id) => document.getElementById(id);

const humanize = (name) => {
  const s = name.replaceAll("_", " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};

// Builds the engine / model / GPU / parameter form from GET /api/options, so the UI can
// never offer something the server would reject. `onChange()` fires on every edit.
export function createSetup(options, onChange) {
  const ui = {
    engines: [...document.querySelectorAll('input[name="engine"]')],
    model: $("model"), custom: $("custom-model"), modelNote: $("model-note"),
    gpu: $("gpu"), gpuNote: $("gpu-note"), params: $("params"), reset: $("params-reset"),
  };
  const customRe = new RegExp(options.custom_model_pattern);
  const presets = Object.fromEntries(options.models.map((m) => [m.id, m]));
  const gpus = Object.fromEntries(options.gpus.map((g) => [g.id, g]));
  // Edited parameter values per engine, kept when the visitor switches engine and back.
  const values = {
    vllm: { ...options.params.vllm.defaults },
    sglang: { ...options.params.sglang.defaults },
  };

  const engine = () => ui.engines.find((r) => r.checked)?.value ?? options.default_engine;
  const isCustom = () => ui.model.value === CUSTOM;
  const modelId = () => (isCustom() ? ui.custom.value.trim() : ui.model.value);

  // ---- fill the selects ----------------------------------------------------------------
  for (const m of options.models) {
    ui.model.append(el("option", { text: m.label, attrs: { value: m.id } }));
  }
  ui.model.append(el("option", { text: "Custom Hugging Face model…", attrs: { value: CUSTOM } }));
  ui.model.value = options.default_model;

  for (const g of options.gpus) {
    const text = `${g.label} · ${g.memory_gb} GB · ~$${g.usd_per_hour.toFixed(2)}/h`;
    ui.gpu.append(el("option", { text, attrs: { value: g.id } }));
  }
  ui.gpu.value = options.default_gpu;
  for (const r of ui.engines) r.checked = r.value === options.default_engine;

  // ---- engine parameter inputs -----------------------------------------------------------
  function paramInput(eng, name, spec) {
    const id = `param-${eng}-${name}`;
    const current = values[eng][name];
    const store = (v) => { values[eng][name] = v; changed(); };
    let input;
    if (spec.enum) {
      input = el("select", { attrs: { id } });
      for (const v of spec.enum) input.append(el("option", { text: v, attrs: { value: v } }));
      input.value = current;
      input.addEventListener("change", () => store(input.value));
    } else if (spec.anyOf) { // optional boolean: GPU default / on / off
      input = el("select", { attrs: { id } });
      for (const [v, text] of [["", "GPU default"], ["true", "yes"], ["false", "no"]]) {
        input.append(el("option", { text, attrs: { value: v } }));
      }
      input.value = current === null ? "" : String(current);
      input.addEventListener("change", () => store(input.value === "" ? null : input.value === "true"));
    } else if (spec.type === "boolean") {
      input = el("input", { attrs: { id, type: "checkbox" } });
      input.checked = current;
      input.addEventListener("change", () => store(input.checked));
      return el("label", { cls: "check", attrs: { for: id, title: spec.description ?? "" } },
        input, humanize(name));
    } else {
      const step = spec.type === "integer" ? "1" : "0.05";
      input = el("input", {
        attrs: { id, type: "number", min: spec.minimum, max: spec.maximum, step },
      });
      input.value = current;
      input.addEventListener("change", () => {
        const n = Number(input.value);
        const ok = input.value !== "" && n >= spec.minimum && n <= spec.maximum
          && (spec.type !== "integer" || Number.isInteger(n));
        input.classList.toggle("invalid", !ok);
        if (ok) store(n);
      });
    }
    return el("div", { cls: "param" },
      el("label", { text: humanize(name), attrs: { for: id, title: spec.description ?? "" } }),
      input,
      el("p", { cls: "hint tiny", text: spec.description ?? "" }));
  }

  function renderParams() {
    const eng = engine();
    const props = options.params[eng].properties;
    ui.params.replaceChildren(...Object.entries(props).map(([n, spec]) => paramInput(eng, n, spec)));
  }

  // ---- notes -----------------------------------------------------------------------------
  function renderNotes() {
    const g = gpus[ui.gpu.value];
    let note = g.note;
    if (g.id === "T4" && engine() === "vllm") note += " vLLM runs without FlashInfer here.";
    ui.gpuNote.textContent = note;

    ui.custom.hidden = !isCustom();
    if (isCustom()) {
      const ok = customRe.test(modelId()) && !modelId().includes("..");
      ui.custom.classList.toggle("invalid", modelId() !== "" && !ok);
      ui.modelNote.textContent = ok
        ? "Custom model: no LoRA personas. It may not fit this GPU or support tool calls."
        : "Enter a Hugging Face repo id like owner/name.";
    } else {
      ui.modelNote.textContent = presets[ui.model.value]?.note ?? "";
    }
  }

  function changed() {
    renderNotes();
    onChange();
  }

  ui.engines.forEach((r) => r.addEventListener("change", () => { renderParams(); changed(); }));
  ui.model.addEventListener("change", changed);
  ui.custom.addEventListener("input", changed);
  ui.gpu.addEventListener("change", changed);
  ui.reset.addEventListener("click", () => {
    const eng = engine();
    values[eng] = { ...options.params[eng].defaults };
    renderParams();
    changed();
  });

  renderParams();
  renderNotes();

  return {
    /** The launch config to send, or null when the custom model id is not valid yet. */
    config() {
      const model = modelId();
      if (!customRe.test(model) && !presets[model]) return null;
      const eng = engine();
      return { engine: eng, model, gpu: ui.gpu.value, [eng]: { ...values[eng] } };
    },
    /** Whether the selected model serves the LoRA personas. */
    hasLora: () => Boolean(presets[modelId()]?.lora),
    contextLen(config) {
      return config.engine === "vllm" ? config.vllm.max_model_len : config.sglang.context_length;
    },
    gpuInfo: (id) => gpus[id],
  };
}
