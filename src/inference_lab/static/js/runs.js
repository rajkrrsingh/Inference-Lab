import { el } from "./dom.js";

const fmt = (v, digits = 0) => (v == null ? "" : v.toFixed(digits));
const COLUMNS = [
  "run", "engine", "model", "gpu", "persona", "tools", "json_output", "temperature",
  "ttft_ms", "tps", "latency_ms", "itl_ms", "completion_tokens", "prompt",
];

function csvCell(value) {
  const s = value == null ? "" : String(value);
  // Quote everything; a leading = + - @ is defused so a spreadsheet never runs it as a formula.
  const safe = /^[=+\-@]/.test(s) ? `'${s}` : s;
  return `"${safe.replaceAll('"', '""')}"`;
}

// The comparison table. Lives in memory only. Every row is self-describing (the server's
// metrics event carries engine, model, GPU and settings), so rows from different engines
// can sit side by side.
export function createRuns(bodyEl, emptyEl, onRerun) {
  let rows = [];

  function render() {
    bodyEl.replaceChildren(...rows.map((r) => {
      const rerun = el("button", { cls: "small", text: "Re-run", attrs: { type: "button" } });
      rerun.addEventListener("click", () => onRerun(r.prompt));
      const settings = [
        r.tools ? "tools" : "no tools", r.json_output ? "JSON" : "text", `t=${r.temperature}`,
      ].join(" · ");
      const cells = [
        r.run, r.engine === "sglang" ? "SGLang" : "vLLM", r.model.split("/").pop(), r.gpu,
        r.prompt, settings, `${fmt(r.ttft_ms)} ms`, `${fmt(r.tps, 1)} tok/s`,
        `${fmt(r.latency_ms)} ms`, r.completion_tokens,
      ];
      const tr = el("tr", { cls: `engine-${r.engine}` },
        ...cells.map((c, i) => el("td", { text: String(c), cls: i === 4 ? "prompt" : "" })),
        el("td", {}, rerun));
      tr.cells[4].title = r.prompt;
      return tr;
    }));
    emptyEl.hidden = rows.length > 0;
  }

  return {
    add(prompt, metrics) {
      rows.push({ ...metrics, prompt, run: rows.length + 1 });
      render();
    },
    clear() {
      rows = [];
      render();
    },
    csv() {
      const lines = [COLUMNS.join(",")];
      for (const r of rows) lines.push(COLUMNS.map((c) => csvCell(r[c])).join(","));
      return lines.join("\n");
    },
    get size() { return rows.length; },
  };
}
