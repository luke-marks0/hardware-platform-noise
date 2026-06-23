from __future__ import annotations

DEFAULT_MODELS = [
    "HuggingFaceTB/SmolLM2-135M",
    "Qwen/Qwen2.5-0.5B",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]

LARGE_MODELS = [
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen2.5-7B",
]

MODEL_SUITES = {
    "default": DEFAULT_MODELS,
    "large": LARGE_MODELS,
    "all": [*DEFAULT_MODELS, *LARGE_MODELS],
}

DEFAULT_IMAGE = "nvcr.io/nvidia/pytorch:25.05-py3"
REMOTE_ROOT = "/workspace/precision_matrix"
REMOTE_SCRIPT = f"{REMOTE_ROOT}/precision_matrix.py"
REMOTE_CONFIG = f"{REMOTE_ROOT}/config.json"

BAD_VAST_STATES = {"exited", "unknown", "offline", "stopped"}
FP8_PRECISION_MARKERS = (
    "fp8",
    "f8",
    "float8",
    "e4m3",
    "e5m2",
)
FP4_PRECISION_MARKERS = (
    "fp4",
    "f4",
    "float4",
    "e2m1",
    "nvfp4",
)
INTEGER_PRECISION_MARKERS = (
    "int8",
    "int32",
    "i8",
    "i32",
    "s8",
    "s32",
)
TENSOR_CORE_KERNEL_MARKERS = (
    "xmma",
    "wgmma",
    "hmma",
    "_mma_",
    "tensorop",
    "tcgen",
)
SCALED_MM_MARKERS = (
    "aten::_scaled_mm",
    "_scaled_mm",
)
CODEBOOK_INT_MARKERS = (
    "_codebook_int32_matmul_kernel",
    "_codebook_block_scaled_int32_matmul_kernel",
    "codebook_int32_matmul",
)
CUBLASLT_GEMM_MARKERS = (
    "nvjet_",
    "cublas",
    "cutlass",
)
FP8_E4M3_MAX = 448.0
FP8_E4M3_CODE_SCALE = 512.0
FP4_E2M1_MAX = 6.0
FP4_E2M1_CODE_SCALE = 2.0
FP4_CODEBOOK_BLOCK_SIZE = 16
INT32_MAX = (1 << 31) - 1
INT64_ACCUM_LIMIT = (1 << 62) - 1
FP8_E4M3_PRECISIONS = {"fp8", "fp8-e4m3", "fp8_e4m3", "e4m3"}
FP8_E5M2_PRECISIONS = {"fp8-e5m2", "fp8_e5m2", "e5m2"}
FP4_E2M1_PRECISIONS = {"fp4", "fp4-e2m1", "fp4_e2m1", "e2m1"}
INT32_PRECISIONS = {"int32", "int-32", "i32"}
NATIVE_PRECISIONS = {"bf16", "bfloat16", "fp16", "float16", "fp32", "float32", "tf32"}
SUPPORTED_PRECISIONS = sorted(
    {"bf16", "fp16", "fp32", "tf32", "fp8-e4m3", "fp8-e5m2", "fp4-e2m1", "int32"}
)

BASE_PROMPTS = [
    (
        "Numerical experiments need fixed inputs, explicit precision settings, "
        "and enough repeated measurements to expose small differences in "
        "floating point accumulation."
    ),
    (
        "A transformer layer mixes matrix products, normalization, activation "
        "functions, and attention. The next-token logits summarize the "
        "effect of those operations on the model distribution."
    ),
    (
        "The same token context is evaluated on each hardware platform so the "
        "teacher-forced scores measure hardware and kernel behavior rather than "
        "prompt selection or sampling drift."
    ),
    (
        "For this run the script records reference tokens, scorer probabilities, "
        "device metadata, software versions, and profiler kernel names used to "
        "verify that low-precision matrix operations reached tensor-core kernels."
    ),
    (
        "Small language models are useful for this smoke test because they fit "
        "comfortably on one GPU, download quickly, and still exercise the same "
        "linear algebra path as larger decoder-only models."
    ),
    (
        "The analysis stage reports directed top1 agreement and added surprisal "
        "bits for each ordered pair of precision conditions."
    ),
]
