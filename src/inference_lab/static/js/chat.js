import { ApiError, openChat } from "./api.js";
import { el } from "./dom.js";
import { readSse } from "./sse.js";

const fmt = (v, unit, digits = 0) => (v == null ? "–" : `${v.toFixed(digits)} ${unit}`);

function metricsText(m) {
  return [
    `TTFT ${fmt(m.ttft_ms, "ms")}`,
    `ITL ${fmt(m.itl_ms, "ms", 1)}`,
    `TPS ${fmt(m.tps, "tok/s", 1)}`,
    `${m.completion_tokens} tokens`,
    `${(m.total_ms / 1000).toFixed(1)} s total`,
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

    /** Sends one user turn and renders the streamed reply. Resolves when the stream ends. */
    async send(text, { creds, sandboxKey, sandboxId, model }, signal) {
      history.push({ role: "user", content: text });
      bubbleMessage("user", text);

      const textEl = el("div", { cls: "bubble" });
      const toolsEl = el("div", { cls: "tools" });
      const metricsEl = el("div", { cls: "metrics" });
      const wrapper = el("div", { cls: "msg assistant" }, toolsEl, textEl, metricsEl);
      add(wrapper);

      let finished = false;
      try {
        const res = await openChat(creds, sandboxKey, { model, sandbox_id: sandboxId, messages: history }, signal);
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
    },
  };
}
