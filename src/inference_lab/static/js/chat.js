import { ApiError, openChat } from "./api.js";
import { el } from "./dom.js";
import { readSse } from "./sse.js";

const fmt = (v, unit, digits = 0) => (v == null ? "–" : `${v.toFixed(digits)} ${unit}`);

function metricsText(m) {
  return [
    `TTFT ${fmt(m.ttft_ms, "ms")}`,
    `TPS ${fmt(m.tps, "tok/s", 1)}`,
    `Latency ${fmt(m.latency_ms, "ms")}`,
    `${m.completion_tokens} tokens`,
    `${m.engine === "sglang" ? "SGLang" : "vLLM"} on ${m.gpu}`,
  ].join(" · ");
}

// Conversation state lives HERE, in the browser. The server is stateless: every turn we
// send the whole history (user / assistant / tool messages) back to it.
export function createChat(logEl) {
  let history = [];

  const scroll = () => { logEl.scrollTop = logEl.scrollHeight; };
  const add = (node) => { logEl.append(node); scroll(); };

  function bubbleMessage(role, text, extraCls = "") {
    const bubble = el("div", { cls: "bubble", text });
    add(el("div", { cls: `msg ${role} ${extraCls}`.trim() }, bubble));
    return bubble;
  }

  return {
    reset() {
      history = [];
      logEl.replaceChildren();
    },

    /** A status line in the chat (e.g. GPU start progress). Returns it for updates. */
    notice(text) {
      const node = el("div", { cls: "notice", text });
      add(node);
      return node;
    },

    /** Shows the user's message. Kept separate so it can appear while the GPU starts. */
    showUser(text) {
      bubbleMessage("user", text);
    },

    /**
     * Sends one user turn and renders the streamed reply. Resolves with the metrics event
     * (or null) when the stream ends.
     */
    async send(text, ctx, signal) {
      history.push({ role: "user", content: text });

      const textEl = el("div", { cls: "bubble" });
      const toolsEl = el("div", { cls: "tools" });
      const metricsEl = el("div", { cls: "metrics" });
      const wrapper = el("div", { cls: "msg assistant" }, toolsEl, textEl, metricsEl);
      add(wrapper);

      const body = {
        persona: ctx.persona,
        sandbox_id: ctx.sandboxId,
        messages: history,
        engine: ctx.config.engine,
        model: ctx.config.model,
        gpu: ctx.config.gpu,
        context_len: ctx.contextLen,
        settings: ctx.settings,
      };
      let finished = false;
      let metrics = null;
      try {
        const res = await openChat(ctx.creds, ctx.sandboxKey, body, signal);
        for await (const { event, data } of readSse(res)) {
          if (event === "token") {
            textEl.textContent += data.text; // textContent: never HTML
          } else if (event === "tool") {
            toolsEl.append(el("span", {
              cls: data.ok ? "tool" : "tool err",
              text: `🔧 ${data.name}(${data.arguments}) → ${data.summary}`,
            }));
          } else if (event === "messages") {
            history.push(...data.messages);
          } else if (event === "metrics") {
            metrics = data;
            metricsEl.textContent = metricsText(data);
          } else if (event === "error") {
            wrapper.classList.add("error");
            textEl.textContent += (textEl.textContent ? "\n\n" : "") + data.message;
          } else if (event === "done") {
            finished = true;
          }
          scroll();
        }
        if (!finished && !signal?.aborted) {
          wrapper.classList.add("error");
          textEl.textContent += "\n\nConnection lost before the reply finished.";
        }
        if (ctx.settings.json_output && metrics) {
          try { // pretty-print the schema-checked reply, still as plain text
            textEl.textContent = JSON.stringify(JSON.parse(textEl.textContent), null, 2);
            textEl.classList.add("json");
          } catch { /* not JSON after all: leave it as streamed */ }
        }
      } catch (e) {
        if (signal?.aborted) {
          textEl.textContent += (textEl.textContent ? " " : "") + "[cancelled]";
        } else {
          wrapper.classList.add("error");
          textEl.textContent = e instanceof ApiError ? e.message : "Could not reach the server.";
          if (e instanceof ApiError && e.status === 413) {
            textEl.textContent += " Use “New chat” to continue.";
          }
        }
      }
      if (!textEl.textContent) textEl.remove();
      if (!toolsEl.children.length) toolsEl.remove();
      return metrics;
    },
  };
}
