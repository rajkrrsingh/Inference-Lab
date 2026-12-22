# Inference Lab

A multi-persona e-commerce and support concierge. The web app is a **stateless orchestrator**
(UI + SSE proxy). All GPU inference runs on the **visitor's own Modal account**; the visitor
pastes a Modal token into the browser, and the server never owns one.

- **Personas:** base `Qwen/Qwen2.5-1.5B-Instruct` plus two LoRA adapters (`ecommerce`, `support`),
  served by vLLM inside a Modal Sandbox on a T4.
- **Tools:** `lookup_order` and `check_inventory` over an in-memory dataset, with a server-side
  tool-call loop.
- **Streaming metrics:** TTFT, ITL, TPS on every reply.

## Security model

| Rule | How it is enforced |
|---|---|
| No developer Modal token |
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
uv run python scripts/smoke_modal.py                      # local, no web server
uv run python scripts/e2e_public.py https://<app-url>     # against a deployed instance
```

## Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `ENVIRONMENT` | `dev` | Set `prod` to disable `/docs` and send HSTS |
| `TRUST_FORWARDED_FOR` | `false` | Set `true` behind Railway's proxy so rate limits are per visitor |
| `LOG_LEVEL` | `INFO` | |
| `GPU_START_GRACE_SECONDS` | `15` | How long `/api/gpu/start` waits before answering (keep well under the host's request timeout) |
| `VLLM_VERSION` | `0.32.0` | vLLM version installed in the sandbox image |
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

- Each visitor's GPU bills **their** Modal account. The sandbox self-terminates after 5 minutes
  idle and 1 hour absolute. The first start downloads the model (about 5 minutes).
- A closed browser tab does not stop the GPU; the idle timeout does.
