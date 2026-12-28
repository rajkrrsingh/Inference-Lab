"""End-to-end check of a DEPLOYED Inference Lab against your own Modal account.

    export MODAL_TOKEN_ID=...  MODAL_TOKEN_SECRET=...   # in YOUR shell only
    uv run python scripts/e2e_public.py https://<your-app>.up.railway.app [vllm|sglang]

Starts a real GPU (billed to your Modal account) with the default model on a T4, chats with
every persona plus one JSON-output reply, then stops it.
Never prints credentials. The sandbox is always stopped in `finally`.
"""

import json
import os
import sys
import time

import httpx

ENGINES = ("vllm", "sglang")
POLL_SECONDS = 3
READY_TIMEOUT = 25 * 60
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CASES = [  # (label, persona, settings, prompt)
    ("base+tools", "base", {"tools": True}, "Where is my order ORD-1004?"),
    ("ecommerce", "ecommerce", {"tools": True}, "Is PHN-100 in stock?"),
    ("support", "support", {"tools": True}, "What is your return policy?"),
    ("base+json", "base", {"tools": True, "json_output": True}, "Where is ORD-1001?"),
]


def chat(
    client: httpx.Client,
    base: str,
    headers: dict[str, str],
    sandbox_id: str,
    engine: str,
    case: tuple[str, str, dict, str],
) -> dict:
    _, persona, settings, prompt = case
    body = {
        "persona": persona,
        "engine": engine,
        "model": MODEL,
        "gpu": "T4",
        "settings": settings,
        "sandbox_id": sandbox_id,
        "messages": [{"role": "user", "content": prompt}],
    }
    seen: dict = {"text": "", "tools": [], "metrics": None, "error": None}
    with client.stream("POST", f"{base}/api/chat", json=body, headers=headers, timeout=120) as r:
        if r.status_code != 200:
            seen["error"] = f"HTTP {r.status_code}"
            return seen
        event = ""
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event == "token":
                    seen["text"] += data["text"]
                elif event == "tool":
                    seen["tools"].append(f"{data['name']} -> {data['summary']}")
                elif event == "metrics":
                    seen["metrics"] = data
                elif event == "error":
                    seen["error"] = data["message"]
    return seen


def main() -> int:
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in ENGINES):
        print(__doc__)
        return 2
    base = sys.argv[1].rstrip("/")
    engine = sys.argv[2] if len(sys.argv) == 3 else "vllm"
    token_id, token_secret = os.environ.get("MODAL_TOKEN_ID"), os.environ.get("MODAL_TOKEN_SECRET")
    if not (token_id and token_secret):
        print("Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in your shell first.")
        return 2
    creds = {"X-Modal-Token-Id": token_id, "X-Modal-Token-Secret": token_secret}
    failures: list[str] = []
    client = httpx.Client(timeout=30)

    health = client.get(f"{base}/healthz")
    print("healthz:", health.status_code, health.text)
    csp = client.get(base).headers.get("content-security-policy", "")
    print("CSP present:", "script-src 'self'" in csp)
    if health.status_code != 200 or "script-src 'self'" not in csp:
        failures.append("health/CSP")

    config = {"engine": engine, "model": MODEL, "gpu": "T4"}
    start = client.post(f"{base}/api/gpu/start", headers=creds, json=config)
    print("start:", start.status_code)
    if start.status_code != 200:
        print(start.text)
        return 1
    info = start.json()
    full = {**creds, "X-Sandbox-Key": info["sandbox_key"]}
    sandbox_id, launch_id = info["sandbox_id"], info["launch_id"]
    try:
        deadline = time.monotonic() + READY_TIMEOUT
        state = info["state"]
        while state != "ready":
            if state in ("failed", "terminated") or time.monotonic() > deadline:
                print("GPU did not become ready:", state)
                return 1
            time.sleep(POLL_SECONDS)
            q = {"launch_id": launch_id, "engine": engine}
            if sandbox_id:
                q["sandbox_id"] = sandbox_id
            status = client.get(f"{base}/api/gpu/status", params=q, headers=full).json()
            state, sandbox_id = status["state"], status.get("sandbox_id") or sandbox_id
            print(f"  state={state} phase={status.get('phase')}", flush=True)
        print("READY")

        for case in CASES:
            label, prompt = case[0], case[3]
            result = chat(client, base, full, sandbox_id, engine, case)
            print(f"\n[{label}] {prompt}")
            print("  tools:", result["tools"] or "none")
            print("  reply:", result["text"][:200].replace("\n", " "))
            print("  metrics:", result["metrics"])
            if result["error"] or not result["text"]:
                failures.append(f"chat:{label}")
            elif case[2].get("json_output"):
                try:
                    json.loads(result["text"])
                except ValueError:
                    failures.append(f"chat:{label} reply is not JSON")
    finally:
        stop = client.post(
            f"{base}/api/gpu/stop",
            headers=creds,
            json={"launch_id": launch_id, "sandbox_id": sandbox_id},
        )
        print("\nstop:", stop.status_code)
    print("FAILED:" if failures else "All checks passed.", failures or "")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
