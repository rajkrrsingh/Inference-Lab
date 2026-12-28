"""Manual smoke test against a REAL Modal GPU. Run it yourself, with your own token:

    export MODAL_TOKEN_ID=ak-...      # only in your own shell; the script never prints them
    export MODAL_TOKEN_SECRET=as-...
    uv run python scripts/smoke_modal.py --engine vllm --gpu T4
    uv run python scripts/smoke_modal.py --engine sglang --gpu T4

It exercises exactly the production code path (ModalLauncher + GpuManager + the same request
adapter the chat uses) and checks:
  1. the sandbox starts and the engine becomes ready (a first run pulls the image: minutes)
  2. /v1/models answers (with the base model, plus the adapters on vLLM)
  3. an unauthenticated request is rejected (the per-sandbox key really works)
  4. every persona answers (LoRA personas only on the LoRA model; SGLang uses lora_path)
  5. a tool-call round trip works
  6. JSON-schema output parses and matches the schema's keys
  7. the sandbox is terminated at the end, even if a step fails
"""

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any, get_args

import httpx
from openai import AsyncOpenAI

from inference_lab.chat.json_schema import REPLY_SCHEMA, RESPONSE_FORMAT
from inference_lab.chat.personas import PERSONAS
from inference_lab.chat.schemas import ChatSettings
from inference_lab.chat.stream import request_kwargs
from inference_lab.config import Settings
from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.engines import (
    DEFAULT_MODEL,
    ENGINE_PORT,
    Engine,
    GpuType,
    LaunchConfig,
    model_info,
)
from inference_lab.gpu.manager import GpuManager, LaunchState
from inference_lab.gpu.modal_launcher import ModalLauncher
from inference_lab.tools.builtin import default_registry

READY_TIMEOUT_S = 25 * 60
PROMPTS = {
    "base": "Say hello in one short sentence.",
    "ecommerce": "I need a phone under $700. What do you recommend?",
    "support": "What is your return policy for a damaged item?",
}


async def complete(client: AsyncOpenAI, **kwargs: Any) -> Any:
    """Non-streaming completion; kwargs come from the chat's own per-engine adapter."""
    return await client.chat.completions.create(**kwargs)


def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--engine", choices=get_args(Engine), default="vllm")
    p.add_argument("--gpu", choices=get_args(GpuType), default="T4")
    p.add_argument("--model", default=DEFAULT_MODEL)
    return p.parse_args()


async def main() -> int:
    args = parse_args()
    token_id = os.environ.get("MODAL_TOKEN_ID")
    token_secret = os.environ.get("MODAL_TOKEN_SECRET")
    if not token_id or not token_secret:
        print("Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in your shell first.")
        return 2

    creds = ModalCredentials(token_id, token_secret)
    settings = Settings()
    cfg = LaunchConfig(engine=args.engine, model=args.model, gpu=args.gpu)
    failures: list[str] = []
    launcher = ModalLauncher(
        settings.vllm_version,
        settings.sglang_version,
        idle_timeout=settings.gpu_idle_timeout_seconds,
        max_lifetime=settings.gpu_max_lifetime_seconds,
    )

    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as http:
        manager = GpuManager(launcher, http, start_grace=15.0)
        step(f"Starting sandbox ({cfg.engine}, {cfg.model}, {cfg.gpu})...")
        started = await manager.start(creds, cfg)
        print(f"launch_id={started.launch_id} sandbox_id={started.sandbox_id}")
        sandbox_key = started.sandbox_key
        status = None
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < READY_TIMEOUT_S:
                status = await manager.status(
                    creds, sandbox_key, started.launch_id, None, cfg.engine
                )
                elapsed = int(time.monotonic() - t0)
                print(f"  [{elapsed:>4}s] {status.state} ({status.phase})", flush=True)
                if status.state in (LaunchState.READY, LaunchState.FAILED, LaunchState.TERMINATED):
                    break
                await asyncio.sleep(3)

            if status is None or status.state is not LaunchState.READY:
                failures.append(f"never became ready: {status}")
                return 1
            print(f"ready after {int(time.monotonic() - t0)}s; models: {status.models}")
            if cfg.model not in status.models:
                failures.append(f"model missing from /v1/models: {cfg.model}")

            tunnel = await manager.tunnel_url(
                creds, status.sandbox_id or "", ENGINE_PORT[cfg.engine]
            )
            step("Unauthenticated request must be rejected")
            anon = await http.get(f"{tunnel}/v1/models")
            print(f"no key -> HTTP {anon.status_code}")
            if anon.status_code != 401:
                failures.append("sandbox accepts requests WITHOUT the key")

            client = AsyncOpenAI(base_url=f"{tunnel}/v1", api_key=sandbox_key)
            plain = ChatSettings(tools=False, temperature=0.3)
            lora = model_info(cfg.model).lora
            for pid, prompt in PROMPTS.items():
                persona = PERSONAS[pid]
                if persona.adapter and not lora:
                    continue
                step(f"Chat as {pid}")
                try:
                    kw = request_kwargs(
                        engine=cfg.engine, model=cfg.model, persona=persona, settings=plain
                    )
                    resp = await complete(
                        client, messages=[{"role": "user", "content": prompt}], **kw
                    )
                    print(f"finish_reason={resp.choices[0].finish_reason}")
                    print(resp.choices[0].message.content)
                except Exception as exc:
                    failures.append(f"chat failed for {pid}: {type(exc).__name__}")

            base_kw = request_kwargs(
                engine=cfg.engine,
                model=cfg.model,
                persona=PERSONAS["base"],
                settings=ChatSettings(temperature=0.0),
            )
            step("Tool calling (tool_choice forced, then auto)")
            registry = default_registry()
            question: list[Any] = [
                {"role": "system", "content": PERSONAS["base"].prompt(tools=True)},
                {"role": "user", "content": "Where is my order ORD-1001?"},
            ]
            for choice_mode in ({"type": "function", "function": {"name": "lookup_order"}}, "auto"):
                try:
                    resp = await complete(
                        client,
                        messages=question,
                        tools=registry.schemas(),
                        tool_choice=choice_mode,
                        **base_kw,
                    )
                except Exception as exc:
                    failures.append(f"tool call failed ({choice_mode}): {type(exc).__name__}")
                    continue
                calls = resp.choices[0].message.tool_calls or []
                print(f"[{'auto' if choice_mode == 'auto' else 'forced'}] calls={len(calls)}")
                for call in calls:
                    fn = call.function
                    outcome = registry.dispatch(fn.name, fn.arguments)
                    print(f"    -> {fn.name}({fn.arguments}) = {json.loads(outcome.content)}")
                if not calls:
                    failures.append(f"no tool call with tool_choice={choice_mode}")

            step("JSON output with the reply schema")
            try:
                resp = await complete(
                    client,
                    messages=[
                        {
                            "role": "system",
                            "content": PERSONAS["base"].prompt(tools=False, json_output=True),
                        },
                        {"role": "user", "content": "Do you sell phones?"},
                    ],
                    response_format=RESPONSE_FORMAT,
                    **base_kw,
                )
                content = resp.choices[0].message.content or ""
                print(content)
                parsed = json.loads(content)
                if set(parsed) != set(REPLY_SCHEMA["properties"]):
                    failures.append(f"JSON keys differ from the schema: {sorted(parsed)}")
            except Exception as exc:
                failures.append(f"JSON output failed: {type(exc).__name__}")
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
