"""Manual smoke test against a REAL Modal GPU. Run it yourself, with your own token:

    export MODAL_TOKEN_ID=ak-...      # only in your own shell; the script never prints them
    export MODAL_TOKEN_SECRET=as-...
    uv run python scripts/smoke_modal.py

It exercises exactly the production code path (ModalLauncher + GpuManager) and checks:
  1. the sandbox starts on a T4 and vLLM becomes ready (first run builds the image: minutes)
  2. /v1/models lists the base model plus the `ecommerce` and `support` adapters
  3. an unauthenticated request is rejected (the per-sandbox key really works)
  4. each of the three model names answers a chat completion
  5. a tool-call round trip works on the base model (hermes parser)
  6. the sandbox is terminated at the end, even if a step fails
"""

import asyncio
import json
import os
import sys
import time

import httpx
from openai import AsyncOpenAI

from inference_lab.config import Settings
from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.manager import GpuManager, LaunchState
from inference_lab.gpu.modal_launcher import ModalLauncher
from inference_lab.gpu.vllm_cmd import BASE_MODEL
from inference_lab.tools.builtin import default_registry

READY_TIMEOUT_S = 20 * 60


def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


async def main() -> int:
    token_id = os.environ.get("MODAL_TOKEN_ID")
    token_secret = os.environ.get("MODAL_TOKEN_SECRET")
    if not token_id or not token_secret:
        print("Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in your shell first.")
        return 2

    creds = ModalCredentials(token_id, token_secret)
    settings = Settings()
    failures: list[str] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as http:
        manager = GpuManager(ModalLauncher(settings.vllm_version), http, start_grace=15.0)
        step(f"Starting sandbox (vLLM {settings.vllm_version}, T4)...")
        started = await manager.start(creds)
        print(
            f"launch_id={started.launch_id} sandbox_id={started.sandbox_id} state={started.state}"
        )
        sandbox_key = started.sandbox_key
        status = None
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < READY_TIMEOUT_S:
                status = await manager.status(creds, sandbox_key, started.launch_id, None)
                print(f"  [{int(time.monotonic() - t0):>4}s] {status.state}", flush=True)
                if status.state in (LaunchState.READY, LaunchState.FAILED, LaunchState.TERMINATED):
                    break
                await asyncio.sleep(3)

            if status is None or status.state is not LaunchState.READY:
                failures.append(f"never became ready: {status}")
                return 1
            print(f"ready after {int(time.monotonic() - t0)}s; models: {status.models}")

            for expected in (BASE_MODEL, "ecommerce", "support"):
                if expected not in status.models:
                    failures.append(f"model missing from /v1/models: {expected}")

            tunnel = await ModalLauncher(settings.vllm_version).get_tunnel_url(
                creds, status.sandbox_id or ""
            )
            if not tunnel:
                failures.append("no tunnel URL for the sandbox")
                return 1
            step("Unauthenticated request must be rejected")
            anon = await http.get(f"{tunnel}/v1/models")
            print(f"no key -> HTTP {anon.status_code}")
            if anon.status_code != 401:
                failures.append("sandbox accepts requests WITHOUT the key (VLLM_API_KEY ignored?)")

            client = AsyncOpenAI(base_url=f"{tunnel}/v1", api_key=sandbox_key)
            # Realistic prompts per persona (a bare "hello" is out-of-distribution for the
            # narrow fine-tunes). Low temperature + repetition penalty to see their best case.
            prompts = {
                BASE_MODEL: "Say hello in one short sentence.",
                "ecommerce": "I need a phone under $700. What do you recommend?",
                "support": "What is your return policy for a damaged item?",
            }
            for model, prompt in prompts.items():
                step(f"Chat with {model}")
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=120,
                        temperature=0.3,
                        extra_body={"repetition_penalty": 1.1},
                    )
                    print(f"finish_reason={resp.choices[0].finish_reason}")
                    print(resp.choices[0].message.content)
                except Exception as exc:
                    failures.append(f"chat failed for {model}: {type(exc).__name__}")

            step("Tool calling on the base model: 3 variants to isolate the cause")
            registry = default_registry()
            system = (
                "You are the store assistant. You MUST call a tool to answer questions "
                "about orders (lookup_order) or stock (check_inventory). Never guess."
            )
            question = {"role": "user", "content": "Where is my order ORD-1001?"}
            variants: dict[str, tuple[list[dict[str, str]], object]] = {
                "A. no system prompt, tool_choice=auto": ([question], "auto"),
                "B. system prompt, tool_choice=auto": (
                    [{"role": "system", "content": system}, question],
                    "auto",
                ),
                "C. system prompt, tool_choice forced": (
                    [{"role": "system", "content": system}, question],
                    {"type": "function", "function": {"name": "lookup_order"}},
                ),
            }
            results: dict[str, bool] = {}
            for label, (msgs, tool_choice) in variants.items():
                resp = await client.chat.completions.create(
                    model=BASE_MODEL,
                    messages=msgs,  # type: ignore[arg-type]
                    tools=registry.schemas(),  # type: ignore[arg-type]
                    tool_choice=tool_choice,  # type: ignore[arg-type]
                    max_tokens=200,
                    temperature=0.0,
                )
                choice = resp.choices[0]
                calls = choice.message.tool_calls or []
                results[label] = bool(calls)
                print(f"[{label}] finish_reason={choice.finish_reason} tool_calls={len(calls)}")
                print(f"    content={choice.message.content!r}")
                for call in calls:
                    fn = call.function  # type: ignore[union-attr]
                    print(f"    -> {fn.name}({fn.arguments})")
                    outcome = registry.dispatch(fn.name, fn.arguments)
                    print(f"    -> result: {json.loads(outcome.content)}")
            keys = list(results)
            if not results[keys[2]]:
                failures.append("forced tool_choice produced no tool call: hermes parser/plumbing")
            elif not results[keys[1]]:
                failures.append(
                    "model ignores tools unless forced (prompting problem, not plumbing)"
                )
            elif not results[keys[0]]:
                print("note: works only WITH a system prompt (we will ship one per persona)")
        finally:
            step("Stopping sandbox")
            await manager.stop(creds, started.launch_id, started.sandbox_id)
            print("terminated.")

    step("RESULT")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
