"""The exact `vllm serve` command run inside the sandbox."""

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_MODULES: dict[str, str] = {
    "ecommerce": "mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned",
    "support": "Ompatil19/SupportLM_V1.0.2",
}
PORT = 8000
MAX_MODEL_LEN = 4096  # context window; the chat budget check uses the same number


def build_vllm_argv(port: int = PORT) -> list[str]:
    """Argv for Sandbox.create (no shell involved, so no quoting/injection concerns).

    The API key is NOT here: argv is visible to `ps`. It is passed as VLLM_API_KEY instead.
    """
    return [
        "vllm",
        "serve",
        BASE_MODEL,
        "--host",
        "0.0.0.0",  # noqa: S104 - must listen on all interfaces inside the sandbox
        "--port",
        str(port),
        "--dtype",
        "half",  # T4 (Turing) has no bfloat16
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        "0.85",
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--lora-modules",
        *(f"{name}={repo}" for name, repo in LORA_MODULES.items()),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
    ]
