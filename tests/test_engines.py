import pytest
from pydantic import ValidationError

from inference_lab.config import Settings
from inference_lab.gpu.engines import (
    BASE_MODEL,
    ENGINE_PORT,
    GPU_CATALOG,
    LORA_MODULES,
    MODEL_PRESETS,
    LaunchConfig,
    build_argv,
    build_env,
    model_info,
    options,
)

KEY = "K" * 40


def _value_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _cfg(**kwargs: object) -> LaunchConfig:
    return LaunchConfig.model_validate(kwargs)


# --- defaults ---------------------------------------------------------------------------


def test_defaults_are_vllm_qwen25_on_a_t4() -> None:
    cfg = LaunchConfig()
    assert (cfg.engine, cfg.model, cfg.gpu) == ("vllm", BASE_MODEL, "T4")
    assert cfg.port == 8000
    assert cfg.context_len == 4096


def test_vllm_default_argv_on_l4() -> None:
    argv = build_argv(_cfg(gpu="L4"), KEY)
    assert argv[:3] == ["vllm", "serve", BASE_MODEL]
    assert _value_after(argv, "--port") == "8000"
    assert _value_after(argv, "--served-model-name") == BASE_MODEL
    assert _value_after(argv, "--gpu-memory-utilization") == "0.6"
    assert _value_after(argv, "--max-model-len") == "4096"
    assert _value_after(argv, "--kv-cache-dtype") == "auto"
    assert _value_after(argv, "--dtype") == "auto"
    assert _value_after(argv, "--attention-backend") == "FLASHINFER"
    assert _value_after(argv, "--max-cudagraph-capture-size") == "128"
    assert _value_after(argv, "--tool-call-parser") == "hermes"
    assert "--enable-auto-tool-choice" in argv


def test_sglang_default_argv_on_l4() -> None:
    argv = build_argv(_cfg(engine="sglang", gpu="L4"), KEY)
    assert argv[:3] == ["python3", "-m", "sglang.launch_server"]
    assert _value_after(argv, "--model-path") == BASE_MODEL
    assert _value_after(argv, "--port") == "30000"
    assert _value_after(argv, "--mem-fraction-static") == "0.6"
    assert _value_after(argv, "--chunked-prefill-size") == "2048"
    assert _value_after(argv, "--context-length") == "4096"
    assert _value_after(argv, "--tool-call-parser") == "qwen"
    assert _value_after(argv, "--attention-backend") == "flashinfer"
    assert _value_after(argv, "--sampling-backend") == "pytorch"
    assert _value_after(argv, "--api-key") == KEY
    for flag in ("--enable-cache-report", "--enable-metrics"):
        assert flag in argv
    assert "--disable-decode-cuda-graph" not in argv  # only a T4 default
    assert "--disable-radix-cache" not in argv


# --- GPU-specific behaviour -------------------------------------------------------------


def test_t4_drops_vllm_flashinfer_and_uses_float16() -> None:
    argv = build_argv(LaunchConfig(), KEY)
    assert "--attention-backend" not in argv
    assert _value_after(argv, "--dtype") == "float16"  # T4 has no bfloat16


def test_t4_disables_sglang_cuda_graphs_by_default_but_can_be_overridden() -> None:
    assert "--disable-decode-cuda-graph" in build_argv(_cfg(engine="sglang"), KEY)
    on = _cfg(engine="sglang", sglang={"disable_cuda_graph": False})
    assert "--disable-decode-cuda-graph" not in build_argv(on, KEY)
    off = _cfg(engine="sglang", gpu="H100", sglang={"disable_cuda_graph": True})
    assert "--disable-decode-cuda-graph" in build_argv(off, KEY)


def test_vllm_flashinfer_can_be_turned_off_elsewhere() -> None:
    cfg = _cfg(gpu="A10G", vllm={"flashinfer_attention": False})
    assert "--attention-backend" not in build_argv(cfg, KEY)


def test_bfloat16_is_rejected_on_a_t4_only() -> None:
    with pytest.raises(ValidationError, match="bfloat16"):
        _cfg(vllm={"dtype": "bfloat16"})
    with pytest.raises(ValidationError, match="bfloat16"):
        _cfg(engine="sglang", sglang={"dtype": "bfloat16"})
    cfg = _cfg(gpu="L4", vllm={"dtype": "bfloat16"})
    assert _value_after(build_argv(cfg, KEY), "--dtype") == "bfloat16"


# --- parameters ---------------------------------------------------------------------------


def test_radix_cache_off_adds_the_disable_flag() -> None:
    cfg = _cfg(engine="sglang", sglang={"radix_cache": False})
    assert "--disable-radix-cache" in build_argv(cfg, KEY)


def test_custom_params_reach_the_argv() -> None:
    cfg = _cfg(
        engine="sglang",
        gpu="A100-80GB",
        sglang={"mem_fraction_static": 0.8, "context_length": 8192, "kv_cache_dtype": "fp8_e4m3"},
    )
    argv = build_argv(cfg, KEY)
    assert _value_after(argv, "--mem-fraction-static") == "0.8"
    assert _value_after(argv, "--context-length") == "8192"
    assert _value_after(argv, "--kv-cache-dtype") == "fp8_e4m3"
    assert cfg.context_len == 8192


@pytest.mark.parametrize(
    "bad",
    [
        {"vllm": {"gpu_memory_utilization": 0.99}},
        {"vllm": {"max_model_len": 100}},
        {"vllm": {"kv_cache_dtype": "int4"}},
        {"vllm": {"extra_flag": "--trust-remote-code"}},
        {"sglang": {"chunked_prefill_size": 1}},
        {"gpu": "B200"},
        {"engine": "tgi"},
        {"flags": ["--trust-remote-code"]},
    ],
)
def test_out_of_range_or_unknown_options_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _cfg(**bad)


# --- models -------------------------------------------------------------------------------


def test_lora_flags_only_for_the_lora_model() -> None:
    for engine in ("vllm", "sglang"):
        argv = build_argv(_cfg(engine=engine), KEY)
        assert "--enable-lora" in argv
        assert _value_after(argv, "--max-lora-rank") == "64"
        for name, repo in LORA_MODULES.items():
            assert f"{name}={repo}" in argv
        other = build_argv(_cfg(engine=engine, model="Qwen/Qwen3-4B"), KEY)
        assert "--enable-lora" not in other


def test_sglang_serves_three_loras_per_batch() -> None:
    argv = build_argv(_cfg(engine="sglang"), KEY)
    assert _value_after(argv, "--max-device-loras") == "3"


def test_custom_model_ids_are_accepted_and_get_conservative_info() -> None:
    cfg = _cfg(model="mistralai/Mistral-7B-Instruct-v0.3", gpu="A10G")
    assert build_argv(cfg, KEY)[2] == "mistralai/Mistral-7B-Instruct-v0.3"
    info = model_info(cfg.model)
    assert not info.lora
    assert not info.qwen3
    assert model_info("Qwen/Qwen3-8B").qwen3


@pytest.mark.parametrize(
    "bad",
    ["../x", "--flag/x", "-a/b", "no-slash", "a/b c", "a/b/c", "owner/..", "a/" + "x" * 200, ""],
)
def test_bad_model_ids_are_rejected(bad: str) -> None:
    with pytest.raises(ValidationError):
        _cfg(model=bad)


def test_trust_remote_code_is_never_passed() -> None:
    for engine in ("vllm", "sglang"):
        assert "--trust-remote-code" not in build_argv(_cfg(engine=engine), KEY)


# --- secrets ------------------------------------------------------------------------------


def test_vllm_api_key_travels_via_env_not_argv() -> None:
    cfg = LaunchConfig()
    assert KEY not in build_argv(cfg, KEY)
    env = build_env(cfg, KEY)
    assert env["VLLM_API_KEY"] == KEY
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert build_env(_cfg(engine="sglang"), KEY) == {}


# --- options ------------------------------------------------------------------------------


def test_options_are_the_single_source_of_truth_for_the_ui() -> None:
    data = options()
    assert data["default_engine"] == "vllm"
    assert data["default_model"] == BASE_MODEL
    assert data["default_gpu"] == "T4"
    assert [e["id"] for e in data["engines"]] == list(ENGINE_PORT)
    assert [m["id"] for m in data["models"]] == list(MODEL_PRESETS)
    assert [g["id"] for g in data["gpus"]] == list(GPU_CATALOG)
    t4 = data["gpus"][0]
    assert (t4["memory_gb"], t4["usd_per_hour"]) == (16, 1.07)
    assert "FlashInfer" in t4["note"]
    assert data["params"]["vllm"]["defaults"]["gpu_memory_utilization"] == 0.6
    assert data["params"]["sglang"]["defaults"]["chunked_prefill_size"] == 2048
    assert data["params"]["sglang"]["properties"]["mem_fraction_static"]["maximum"] == 0.95


# Flags SGLang 1.0 removed or renamed; passing a removed one aborts the server at startup.
SGLANG_1_REMOVED = ["--disable-cuda-graph", "--cuda-graph-max-bs", "--max-loras-per-batch"]


@pytest.mark.parametrize("gpu", ["T4", "L4", "H100"])
def test_sglang_argv_uses_only_flags_that_exist_in_sglang_1(gpu: str) -> None:
    cfg = _cfg(engine="sglang", gpu=gpu, sglang={"radix_cache": False, "disable_cuda_graph": True})
    argv = build_argv(cfg, KEY)
    for flag in SGLANG_1_REMOVED:
        assert flag not in argv
    assert _value_after(argv, "--cuda-graph-max-bs-decode") == "128"
    assert "--disable-prefill-cuda-graph" in argv


def test_sglang_image_tag_is_a_real_release() -> None:
    # 0.6.x never existed (0.5.23 -> 1.0.0); the tag must match the flags above.
    assert Settings().sglang_version == "1.0.1"


# Copied from `sglang serve --help` of lmsysorg/sglang:v1.0.1 (the image tag in config.py).
# If SGLANG_VERSION changes, re-check these against the new image's --help.
SGLANG_1_0_1_FLAGS = {
    "--model-path",
    "--host",
    "--port",
    "--served-model-name",
    "--mem-fraction-static",
    "--context-length",
    "--chunked-prefill-size",
    "--kv-cache-dtype",
    "--dtype",
    "--enable-cache-report",
    "--enable-metrics",
    "--tool-call-parser",
    "--attention-backend",
    "--sampling-backend",
    "--cuda-graph-max-bs-decode",
    "--api-key",
    "--enable-lora",
    "--max-lora-rank",
    "--max-device-loras",
    "--lora-paths",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--disable-radix-cache",
}
SGLANG_1_0_1_CHOICES = {
    "--kv-cache-dtype": {"auto", "fp8_e5m2", "fp8_e4m3", "bf16", "bfloat16", "int8"},
    "--dtype": {"auto", "half", "float16", "bfloat16", "float", "float32"},
    "--attention-backend": {"triton", "torch_native", "flashinfer", "fa3", "fa4"},
    "--sampling-backend": {"pytorch", "flashinfer"},
    "--tool-call-parser": {"qwen", "hermes", "qwen3_coder", "llama3", "mistral"},
}


@pytest.mark.parametrize("gpu", ["T4", "L4"])
@pytest.mark.parametrize("kv", ["auto", "fp8_e4m3", "fp8_e5m2"])
def test_sglang_argv_matches_the_real_v1_0_1_cli(gpu: str, kv: str) -> None:
    dtype = "float16" if gpu == "T4" else "bfloat16"
    cfg = _cfg(
        engine="sglang",
        gpu=gpu,
        sglang={
            "kv_cache_dtype": kv,
            "dtype": dtype,
            "radix_cache": False,
            "disable_cuda_graph": True,
        },
    )
    argv = build_argv(cfg, KEY)[3:]  # skip "python3 -m sglang.launch_server"
    flags = {a for a in argv if a.startswith("--")}
    assert flags <= SGLANG_1_0_1_FLAGS, flags - SGLANG_1_0_1_FLAGS
    for flag, allowed in SGLANG_1_0_1_CHOICES.items():
        assert _value_after(argv, flag) in allowed, flag
