# Inference Lab

A multi-persona e-commerce and support concierge. The web app is a **stateless orchestrator**
(UI + SSE proxy). All GPU inference runs on the **visitor's own Modal account**; the visitor
pastes a Modal token into the browser, and the server never owns one.

- **Engines:** vLLM (default) or SGLang, one at a time, inside a Modal Sandbox on the GPU the
  visitor picks. The launch parameters are editable within whitelisted ranges, never as raw flags.
- **Lazy start:** the first message starts the GPU and the server, and the chat shows the progress
  (creating the sandbox → loading the model → ready). "Warm up now" starts it ahead of time.
- **Personas:** base model plus two LoRA adapters (`ecommerce`, `support`) on
  `Qwen/Qwen2.5-1.5B-Instruct`. Other models get the base persona only.
- **Chat settings:** tool calls on/off (`lookup_order`, `check_inventory`, server-side loop),
  JSON output on/off (enforced with a JSON schema), and temperature.
- **Metrics on every reply:** TTFT, TPS, latency, ITL and tokens, measured identically for both
  engines. Each reply is logged in a runs table with Re-run and Copy as CSV.

![Home page: Modal token, engine, model and GPU on the left; chat in the middle; the runs table below](src/inference_lab/static/images/home-page.png)

![Engine parameters: memory utilization, max model length, KV cache dtype, dtype, CUDA graph size, and FlashInfer](src/inference_lab/static/images/settings.png)

### Models and GPUs

| Model | Notes |
|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | Default; LoRA personas; runs on both engines on a T4 |
| `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-4B-AWQ` | Thinking turned off per request |
| Any `owner/name` Hugging Face repo | Validated id, no remote code; it may not fit the GPU |

| GPU | Memory | ~$/h | Note |
|---|---|---|---|
| T4 (default) | 16 GB | 1.07 | vLLM runs without FlashInfer attention; float16 only; SGLang disables CUDA graphs |
| L4 | 24 GB | 1.28 | The lesson's numbers come from this GPU |
| A10G | 24 GB | 1.58 | Fast for small models |
| A100 40GB | 40 GB | 2.58 | Large memory, very fast |
| A100 80GB | 80 GB | 2.98 | Largest A100 |
| H100 | 80 GB | 4.43 | Fastest, most expensive |

### Comparing engines

Both engines are measured at the same point (the orchestrator's stream from the GPU), so the
numbers are comparable. TTFT is the time to the first *visible* token, TPS is the tokens after
the first divided by the generation time, and latency runs from the request to the last chunk,
including tool rounds. Ask a prompt on vLLM, switch the engine to SGLang (the next message
restarts the GPU), then press **Re-run** on the first row. Use the same GPU, model and
temperature for a fair comparison.

## Security model

| Rule | How it is enforced |
|---|---|
| No developer Modal token | No credential setting exists; the visitor's token arrives with each request |
| Credentials only in headers | `X-Modal-Token-Id` / `X-Modal-Token-Secret`; query-string credentials get a 400 |
| Never logged | Own access log (method, path, status only); error shield logs exception *type* only; leak tests at DEBUG level |
| Ephemeral state | In-memory only; wiped on Stop GPU; no DB, Redis, cookies, files |
| Browser | Strict CSP (no inline code), no HTML injection (`textContent` only), token in `localStorage` **only** if "Remember" is ticked |

## Develop

```bash
make install         # uv sync + pre-commit hooks
make run             # http://127.0.0.1:8000
make check           # ruff + mypy strict + pytest (coverage gate 95%)
make audit           # dependency vulnerability scan
```

Real-GPU checks (use your own token, in your own shell; billed to your Modal account):

```bash
export MODAL_TOKEN_ID=...  MODAL_TOKEN_SECRET=...
uv run python scripts/smoke_modal.py --engine vllm --gpu T4     # local, no web server
uv run python scripts/smoke_modal.py --engine sglang --gpu T4
uv run python scripts/e2e_public.py https://<app-url> sglang    # against a deployed instance
```

## Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `ENVIRONMENT` | `dev` | Set `prod` to disable `/docs` and send HSTS |
| `TRUST_FORWARDED_FOR` | `false` | Set `true` behind Railway's proxy so rate limits are per visitor |
| `LOG_LEVEL` | `INFO` | |
| `GPU_START_GRACE_SECONDS` | `15` | How long `/api/gpu/start` waits before answering (keep well under the host's request timeout) |
| `VLLM_VERSION` | `0.32.0` | Tag of the `vllm/vllm-openai` image |
| `SGLANG_VERSION` | `1.0.1` | Tag of the `lmsysorg/sglang` image |
| `GPU_IDLE_TIMEOUT_SECONDS` | `1800` | Sandbox stops after this long without requests (also the UI's countdown) |
| `GPU_MAX_LIFETIME_SECONDS` | `14400` | Hard cap on a sandbox's lifetime |
| `PORT` | `8000` | Injected by Railway |

There are intentionally **no** Modal credential variables.

## Deploy to Railway

The `Procfile` is the start command (Railpack reads its `web:` process):
`web: uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1`. Keep **one worker**: rate limits
and GPU launch records live in process memory.

1. Push this repo to GitHub.
2. Railway dashboard: **New Project → Deploy from GitHub repo**, pick the repo.
3. **Variables:** `ENVIRONMENT=prod`, `TRUST_FORWARDED_FOR=true`.
4. **Settings → Deploy → Healthcheck Path:** `/healthz`.
5. **Settings → Networking → Generate Domain.**
6. Verify: `uv run python scripts/e2e_public.py https://<generated-domain>`.

Python comes from `.python-version` (3.13). Memory is about 135 MB, well under 512 MB.

Health check and variables are set in the dashboard on purpose: Railway has deprecated
`railway.json` (it stops being read on 2027-01-01).

## Cost and safety notes

- Each visitor's GPU bills **their** Modal account. Nothing runs until the visitor sends a message
  (or presses "Warm up now"). The first start pulls the engine image and the model, which takes
  several minutes.
- **Stop GPU** terminates the sandbox at once. With the tab open, the page stops the GPU itself
  after 30 minutes without activity. If the tab is closed, Modal's `idle_timeout` (30 min) stops it,
  and the 4-hour lifetime cap is the final backstop.
- Changing the engine, model, GPU or parameters while a GPU is running stops it and starts a new
  one on the next message, so only one GPU per visitor is ever billed.
