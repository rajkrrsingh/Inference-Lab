import { gpuStatus, startGpu, stopGpu } from "./api.js";

const POLL_MS = 3000;
const ENDED = ["failed", "terminated", "stopped"];

const sameConfig = (a, b) => a !== null && JSON.stringify(a) === JSON.stringify(b);

// Owns the GPU lifecycle. All secrets live in this closure (memory only) and are dropped
// on stop. `onChange` receives a read-only snapshot after every transition.
export function createGpu(onChange) {
  const blank = () => ({
    state: "stopped", phase: null, error: null, launchId: null, sandboxId: null,
    key: null, creds: null, config: null,
  });
  let s = blank();
  let timer = null;
  let generation = 0; // invalidates in-flight polls after stop/restart
  let waiters = []; // ensureReady() promises waiting for "ready" (or a failure)

  const settle = () => {
    if (s.state === "ready") {
      waiters.forEach((w) => w.resolve());
    } else if (ENDED.includes(s.state)) {
      const err = new Error(s.error || "The GPU stopped before it was ready.");
      waiters.forEach((w) => w.reject(err));
    } else {
      return;
    }
    waiters = [];
  };

  const set = (patch) => {
    s = { ...s, ...patch };
    onChange({
      state: s.state, phase: s.phase, error: s.error, sandboxId: s.sandboxId,
      key: s.key, creds: s.creds, config: s.config,
    });
    settle();
  };

  const waitReady = () => new Promise((resolve, reject) => waiters.push({ resolve, reject }));

  async function poll(myGen) {
    if (myGen !== generation) return;
    try {
      const r = await gpuStatus(s.creds, s.key, {
        launchId: s.launchId, sandboxId: s.sandboxId, engine: s.config?.engine,
      });
      if (myGen !== generation) return;
      set({ state: r.state, phase: r.phase, error: r.error, sandboxId: r.sandbox_id ?? s.sandboxId });
      if (r.state === "starting") timer = setTimeout(() => poll(myGen), POLL_MS);
    } catch (e) {
      if (myGen !== generation) return;
      if (e.status === 401 || e.status === 404) set({ state: "failed", error: e.message });
      else timer = setTimeout(() => poll(myGen), POLL_MS); // transient network error: retry
    }
  }

  const api = {
    async start(creds, config) {
      generation += 1;
      clearTimeout(timer);
      const myGen = generation;
      s = { ...blank(), creds, config };
      set({ state: "starting", phase: "creating" });
      try {
        const r = await startGpu(creds, config);
        if (myGen !== generation) return;
        set({
          launchId: r.launch_id, sandboxId: r.sandbox_id, key: r.sandbox_key,
          state: r.state, error: r.error,
        });
        if (r.state === "starting") timer = setTimeout(() => poll(myGen), POLL_MS);
      } catch (e) {
        if (myGen === generation) set({ state: "failed", error: e.message });
      }
    },

    /** True when a GPU is up (or coming up) with exactly this config. */
    matches: (config) => ["starting", "ready"].includes(s.state) && sameConfig(s.config, config),

    /** Resolves once a GPU with this config is ready, starting (or restarting) one if needed. */
    async ensureReady(creds, config) {
      if (s.state === "ready" && sameConfig(s.config, config)) return;
      if (s.state === "starting" && sameConfig(s.config, config)) return waitReady();
      if (s.launchId || s.sandboxId) await api.stop(); // other settings: replace the GPU
      const ready = waitReady();
      api.start(creds, config);
      return ready;
    },

    // One-off status check. Never loops.
    refresh: () => (s.creds && s.key ? poll(generation) : Promise.resolve()),

    async stop(reason = null) {
      generation += 1; // any in-flight poll is now stale
      clearTimeout(timer);
      const { creds, launchId, sandboxId } = s;
      let error = reason;
      if (creds && (launchId || sandboxId)) {
        set({ state: "stopping" });
        try {
          await stopGpu(creds, { launchId, sandboxId });
        } catch (e) {
          error = `${e.message} Check your Modal dashboard to confirm the sandbox is gone.`;
        }
      }
      s = blank(); // wipe ids, sandbox key and credential references
      set({ error });
    },
  };
  return api;
}
