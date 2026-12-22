import { gpuStatus, startGpu, stopGpu } from "./api.js";

const POLL_MS = 3000;

// Owns the GPU lifecycle. All secrets live in this closure (memory only) and are dropped
// on stop. `onChange` receives a read-only snapshot after every transition.
export function createGpu(onChange) {
  const blank = () => ({
    state: "stopped", error: null, launchId: null, sandboxId: null, key: null, creds: null,
  });
  let s = blank();
  let timer = null;
  let generation = 0; // invalidates in-flight polls after stop/restart

  const set = (patch) => {
    s = { ...s, ...patch };
    onChange({ state: s.state, error: s.error, sandboxId: s.sandboxId, key: s.key, creds: s.creds });
  };

  async function poll(myGen) {
    if (myGen !== generation) return;
    try {
      const r = await gpuStatus(s.creds, s.key, { launchId: s.launchId, sandboxId: s.sandboxId });
      if (myGen !== generation) return;
      set({ state: r.state, error: r.error, sandboxId: r.sandbox_id ?? s.sandboxId });
      if (r.state === "starting") timer = setTimeout(() => poll(myGen), POLL_MS);
    } catch (e) {
      if (myGen !== generation) return;
      if (e.status === 401 || e.status === 404) set({ state: "failed", error: e.message });
      else timer = setTimeout(() => poll(myGen), POLL_MS); // transient network error: retry
    }
  }

  return {
    async start(creds) {
      generation += 1;
      clearTimeout(timer);
      const myGen = generation;
      s = { ...blank(), creds };
      set({ state: "starting" });
      try {
        const r = await startGpu(creds);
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

    // One-off status check (used when the idle window elapses). Never loops.
    refresh: () => (s.creds && s.key ? poll(generation) : Promise.resolve()),

    async stop() {
      generation += 1; // any in-flight poll is now stale
      clearTimeout(timer);
      const { creds, launchId, sandboxId } = s;
      let error = null;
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
}
