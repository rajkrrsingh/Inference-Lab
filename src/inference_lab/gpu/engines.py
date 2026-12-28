"""What the visitor may launch: engine, model, GPU and a WHITELIST of engine parameters.

Every launch option the browser can send is a typed, range-checked field here. Raw flags are
never accepted, so a visitor cannot smuggle in `--trust-remote-code` or anything else. The
same module builds the exact argv for each engine and is the single source of truth served
to the UI by GET /api/options.
"""

import re
from dataclasses import asdict, dataclass
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Engine = Literal["vllm", "sglang"]
GpuType = Literal["T4", "L4", "A10G", "A100-40GB", "A100-80GB", "H100"]
KvDtype = Literal["auto", "fp8_e4m3", "fp8_e5m2"]
Dtype = Literal["auto", "float16", "bfloat16"]

DEFAULT_ENGINE: Engine = "vllm"
DEFAULT_GPU: GpuType = "T4"
ENGINE_PORT: dict[str, int] = {"vllm": 8000, "sglang": 30000}
ENGINE_LABEL: dict[str, str] = {"vllm": "vLLM", "sglang": "SGLang"}

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_MODEL = BASE_MODEL
# Both adapters were fine-tuned on Qwen2.5-1.5B, so they are only loaded for that model.
LORA_MODULES: dict[str, str] = {
    "ecommerce": "mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned",
    "support": "Ompatil19/SupportLM_V1.0.2",
}
MAX_LORA_RANK = 64  # the adapters above need rank 64

# owner/name, Hugging Face style. No leading "-" (cannot look like a flag), no "..", no spaces.
CUSTOM_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9._-]{1,96}$")


@dataclass(frozen=True, slots=True)
class GpuInfo:
    id: str
    memory_gb: int
    usd_per_hour: float
    note: str


GPU_CATALOG: dict[str, GpuInfo] = {
    g.id: g
    for g in (
        GpuInfo("T4", 16, 1.07, "Too old for this lab: vLLM refuses FlashInfer on it."),
        GpuInfo("L4", 24, 1.28, "The lesson's numbers come from this GPU."),
        GpuInfo("A10G", 24, 1.58, "Fast for small models."),
        GpuInfo("A100-40GB", 40, 2.58, "Large memory, very fast."),
        GpuInfo("A100-80GB", 80, 2.98, "Largest A100."),
        GpuInfo("H100", 80, 4.43, "Fastest, most expensive."),
    )
}
GPU_LABEL: dict[str, str] = {"A100-40GB": "A100 40 GB", "A100-80GB": "A100 80 GB"}


@dataclass(frozen=True, slots=True)
class ModelInfo:
    id: str
    label: str
    lora: bool = False  # serves the ecommerce/support adapters
    qwen3: bool = False  # hybrid-thinking chat template: thinking is turned off per request
    note: str = ""


MODEL_PRESETS: dict[str, ModelInfo] = {
    m.id: m
    for m in (
        ModelInfo(
            BASE_MODEL, "Qwen2.5 1.5B Instruct", lora=True, note="Default. Has the LoRA personas."
        ),
        ModelInfo("Qwen/Qwen3-1.7B", "Qwen3 1.7B", qwen3=True, note="Smaller Qwen3."),
        ModelInfo("Qwen/Qwen3-4B", "Qwen3 4B", qwen3=True, note="16-bit weights, about 8 GB."),
        ModelInfo("Qwen/Qwen3-4B-AWQ", "Qwen3 4B AWQ", qwen3=True, note="4-bit weights."),
    )
}


def model_info(model: str) -> ModelInfo:
    """Preset info, or a conservative default for a custom model (no LoRA, no extras)."""
    preset = MODEL_PRESETS.get(model)
    if preset is not None:
        return preset
    return ModelInfo(model, model, qwen3=model.lower().startswith("qwen/qwen3"))


def validate_model_id(value: str) -> str:
    if value in MODEL_PRESETS:
        return value
    if not CUSTOM_MODEL_RE.fullmatch(value) or ".." in value:
        raise ValueError("model must be a Hugging Face repo id like owner/name")
    return value


ModelId = Annotated[str, Field(max_length=161)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VllmParams(_Strict):
    gpu_memory_utilization: float = Field(
        default=0.6, ge=0.3, le=0.95, description="Share of GPU memory for weights + KV cache."
    )
    max_model_len: int = Field(
        default=4096, ge=1024, le=32768, description="Longest chat (prompt + answer) per request."
    )
    kv_cache_dtype: KvDtype = Field(
        default="auto", description="KV cache format: auto = 16 bits, like the model."
    )
    dtype: Dtype = Field(default="auto", description="16-bit format of the maths.")
    max_cudagraph_capture_size: int = Field(
        default=128, ge=1, le=512, description="Largest batch recorded as a CUDA graph."
    )
    flashinfer_attention: bool = Field(
        default=True, description="FlashInfer attention kernels. Ignored on a T4."
    )


class SglangParams(_Strict):
    mem_fraction_static: float = Field(
        default=0.6, ge=0.3, le=0.95, description="Share of GPU memory for weights + KV slots."
    )
    context_length: int = Field(
        default=4096, ge=1024, le=32768, description="Longest chat (prompt + answer) per request."
    )
    chunked_prefill_size: int = Field(
        default=2048,
        ge=256,
        le=16384,
        description="Most prompt tokens per prefill pass; longer prompts go in pieces.",
    )
    radix_cache: bool = Field(
        default=True, description="Keep finished chats in the radix tree for prefix reuse."
    )
    kv_cache_dtype: KvDtype = Field(
        default="auto", description="KV cache format: auto = 16 bits, like the model."
    )
    dtype: Dtype = Field(default="auto", description="16-bit format of the maths.")
    disable_cuda_graph: bool | None = Field(
        default=None,
        description="Skip CUDA graphs. Default: on for a T4 (starts ~2 min faster), else off.",
    )
    cuda_graph_max_bs: int = Field(
        default=128, ge=1, le=512, description="Largest batch recorded as a CUDA graph."
    )


class LaunchConfig(_Strict):
    engine: Engine = DEFAULT_ENGINE
    model: ModelId = DEFAULT_MODEL
    gpu: GpuType = DEFAULT_GPU
    vllm: VllmParams = VllmParams()
    sglang: SglangParams = SglangParams()

    @field_validator("model")
    @classmethod
    def _model(cls, value: str) -> str:
        return validate_model_id(value)

    @model_validator(mode="after")
    def _gpu_supports_dtype(self) -> Self:
        if self.gpu == "T4" and self.params.dtype == "bfloat16":
            raise ValueError("a T4 has no bfloat16: use auto or float16")
        return self

    @property
    def params(self) -> VllmParams | SglangParams:
        return self.vllm if self.engine == "vllm" else self.sglang

    @property
    def port(self) -> int:
        return ENGINE_PORT[self.engine]

    @property
    def context_len(self) -> int:
        return self.vllm.max_model_len if self.engine == "vllm" else self.sglang.context_length

    @property
    def uses_flashinfer_attention(self) -> bool:
        if self.engine == "sglang":
            return True
        return self.vllm.flashinfer_attention and self.gpu != "T4"

    @property
    def cuda_graph_disabled(self) -> bool:
        flag = self.sglang.disable_cuda_graph
        return self.gpu == "T4" if flag is None else flag


def _dtype(value: str, gpu: str) -> str:
    # "auto" keeps the checkpoint's own format, but Qwen ships bfloat16, which a T4 lacks.
    return "float16" if value == "auto" and gpu == "T4" else value


def _vllm_argv(cfg: LaunchConfig) -> list[str]:
    p = cfg.vllm
    argv = [
        "vllm",
        "serve",
        cfg.model,
        "--host",
        "0.0.0.0",  # noqa: S104 - must listen on all interfaces inside the sandbox
        "--port",
        str(cfg.port),
        "--served-model-name",
        cfg.model,
        "--gpu-memory-utilization",
        str(p.gpu_memory_utilization),
        "--max-model-len",
        str(p.max_model_len),
        "--kv-cache-dtype",
        p.kv_cache_dtype,
        "--dtype",
        _dtype(p.dtype, cfg.gpu),
        "--max-cudagraph-capture-size",
        str(p.max_cudagraph_capture_size),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
    ]
    if cfg.uses_flashinfer_attention:
        argv += ["--attention-backend", "FLASHINFER"]
    if model_info(cfg.model).lora:
        argv += ["--enable-lora", "--max-lora-rank", str(MAX_LORA_RANK), "--lora-modules"]
        argv += [f"{name}={repo}" for name, repo in LORA_MODULES.items()]
    return argv


def _sglang_argv(cfg: LaunchConfig, api_key: str) -> list[str]:
    p = cfg.sglang
    argv = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        cfg.model,
        "--host",
        "0.0.0.0",  # noqa: S104 - must listen on all interfaces inside the sandbox
        "--port",
        str(cfg.port),
        "--served-model-name",
        cfg.model,
        "--mem-fraction-static",
        str(p.mem_fraction_static),
        "--context-length",
        str(p.context_length),
        "--chunked-prefill-size",
        str(p.chunked_prefill_size),
        "--kv-cache-dtype",
        p.kv_cache_dtype,
        "--dtype",
        _dtype(p.dtype, cfg.gpu),
        "--enable-cache-report",  # replies say how many prompt tokens came from the cache
        "--enable-metrics",  # running totals at /metrics
        "--tool-call-parser",
        "qwen",  # SGLang 1.0 renamed the Qwen2.5 parser from qwen25 (now rejected) to qwen
        "--attention-backend",
        "flashinfer",
        "--sampling-backend",
        "pytorch",
        "--cuda-graph-max-bs-decode",  # SGLang 1.0 split the old --cuda-graph-max-bs per phase
        str(p.cuda_graph_max_bs),
        # SGLang reads its key only from the command line. argv is visible to `ps` inside the
        # sandbox, which belongs to the visitor alone, and the key is per-sandbox and random.
        "--api-key",
        api_key,
    ]
    if model_info(cfg.model).lora:
        argv += [
            "--enable-lora",
            "--max-lora-rank",
            str(MAX_LORA_RANK),
            "--max-device-loras",  # 1.0 name of --max-loras-per-batch
            "3",  # GPU slots: 2 adapters + the base model
            "--lora-paths",
            *(f"{name}={repo}" for name, repo in LORA_MODULES.items()),
        ]
    if cfg.cuda_graph_disabled:
        # SGLang 1.0 removed --disable-cuda-graph (passing it aborts the launch).
        argv += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
    if not p.radix_cache:
        argv.append("--disable-radix-cache")
    return argv


def build_argv(cfg: LaunchConfig, api_key: str) -> list[str]:
    """Argv for Sandbox.create (no shell involved, so no quoting/injection concerns)."""
    return _vllm_argv(cfg) if cfg.engine == "vllm" else _sglang_argv(cfg, api_key)


def build_env(cfg: LaunchConfig, api_key: str) -> dict[str, str]:
    if cfg.engine == "vllm":
        # vLLM reads its key from env, so it stays out of argv. Sample with PyTorch, as SGLang.
        return {"VLLM_API_KEY": api_key, "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    return {}


def _param_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    return {"defaults": model().model_dump(), "properties": schema["properties"]}


def options() -> dict[str, Any]:
    """Everything the setup form needs, for GET /api/options."""
    return {
        "engines": [
            {"id": e, "label": ENGINE_LABEL[e], "port": ENGINE_PORT[e]} for e in ENGINE_PORT
        ],
        "default_engine": DEFAULT_ENGINE,
        "models": [asdict(m) for m in MODEL_PRESETS.values()],
        "default_model": DEFAULT_MODEL,
        "gpus": [{**asdict(g), "label": GPU_LABEL.get(g.id, g.id)} for g in GPU_CATALOG.values()],
        "default_gpu": DEFAULT_GPU,
        "params": {"vllm": _param_schema(VllmParams), "sglang": _param_schema(SglangParams)},
        "custom_model_pattern": CUSTOM_MODEL_RE.pattern,
    }
