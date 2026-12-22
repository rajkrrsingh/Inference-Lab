from inference_lab.gpu.vllm_cmd import BASE_MODEL, LORA_MODULES, PORT, build_vllm_argv


def _value_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_required_flags_present() -> None:
    argv = build_vllm_argv()
    assert argv[:3] == ["vllm", "serve", BASE_MODEL]
    assert "--enable-lora" in argv
    assert _value_after(argv, "--max-lora-rank") == "64"
    assert "--enable-auto-tool-choice" in argv
    assert _value_after(argv, "--tool-call-parser") == "hermes"
    assert _value_after(argv, "--max-model-len") == "4096"
    assert _value_after(argv, "--gpu-memory-utilization") == "0.85"
    assert _value_after(argv, "--port") == str(PORT)


def test_t4_needs_half_precision() -> None:
    assert _value_after(build_vllm_argv(), "--dtype") == "half"


def test_both_adapters_are_registered_by_name() -> None:
    argv = build_vllm_argv()
    start = argv.index("--lora-modules") + 1
    registered = argv[start : start + len(LORA_MODULES)]
    assert sorted(registered) == sorted(f"{n}={repo}" for n, repo in LORA_MODULES.items())
    assert set(LORA_MODULES) == {"ecommerce", "support"}


def test_api_key_never_appears_in_argv() -> None:
    """argv is visible via `ps` inside the sandbox; the key travels via env (VLLM_API_KEY)."""
    argv = build_vllm_argv()
    assert "--api-key" not in argv
