from __future__ import annotations

import shlex

from .constants import REMOTE_CONFIG, REMOTE_ROOT, REMOTE_SCRIPT


def remote_bootstrap_command(
    install_te: bool,
    fp8_backend: str,
    *,
    upgrade_te: bool = True,
    require_fp4: bool = False,
) -> str:
    packages = [
        "transformers",
        "accelerate",
        "sentencepiece",
        "protobuf",
        "safetensors",
        "datasets",
    ]
    use_te = install_te or fp8_backend == "transformer-engine"
    if use_te and upgrade_te:
        packages.append("transformer-engine[pytorch]")
    package_text = " ".join(shlex.quote(pkg) for pkg in packages)
    ensure_te_lines: list[str] = []
    if use_te and not upgrade_te:
        ensure_te_lines = [
            "python - <<'PY'",
            "import transformer_engine.pytorch as te",
            "print('using bundled transformer_engine', getattr(te, '__version__', 'unknown'))",
            "PY",
        ]
    return "\n".join(
        [
            "set -euo pipefail",
            f"mkdir -p {REMOTE_ROOT}",
            f"cd {REMOTE_ROOT}",
            "python -m pip install --upgrade --no-cache-dir pip",
            f"python -m pip install --upgrade --no-cache-dir {package_text}",
            *ensure_te_lines,
            "python - <<'PY'",
            "import torch",
            "print('torch', torch.__version__, 'cuda', torch.version.cuda)",
            "print('float8_e4m3fn', hasattr(torch, 'float8_e4m3fn'))",
            (
                "import transformer_engine.pytorch as te\n"
                "print('transformer_engine', getattr(te, '__version__', 'unknown'))\n"
                "checker = getattr(te, 'is_nvfp4_available', None)\n"
                "nvfp4 = checker(return_reason=True) if checker is not None else (False, 'missing is_nvfp4_available')\n"
                "print('nvfp4_available', nvfp4)\n"
                + (
                    "if not (nvfp4[0] if isinstance(nvfp4, tuple) else bool(nvfp4)):\n"
                    "    raise SystemExit(f'NVFP4 is required but unavailable: {nvfp4}')\n"
                    if require_fp4
                    else ""
                )
                if use_te
                else "print('transformer_engine', 'not-used')"
            ),
            "print('device', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))",
            "PY",
        ]
    )


def remote_rollout_reference_command(label: str) -> str:
    return "\n".join(
        [
            "set -euo pipefail",
            f"cd {REMOTE_ROOT}",
            "export HF_HOME=/workspace/hf",
            "export HUGGINGFACE_HUB_CACHE=/workspace/hf/hub",
            "export TRANSFORMERS_CACHE=/workspace/hf/transformers",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            (
                "python "
                f"{REMOTE_SCRIPT} rollout-reference "
                f"--config {REMOTE_CONFIG} "
                f"--gpu-label {shlex.quote(label)} "
                f"--output-dir {REMOTE_ROOT}/rollouts/refs/{shlex.quote(label)}"
            ),
        ]
    )


def remote_rollout_evaluate_command(candidate_label: str, reference_label: str) -> str:
    direction = f"{reference_label}_to_{candidate_label}"
    return "\n".join(
        [
            "set -euo pipefail",
            f"cd {REMOTE_ROOT}",
            "export HF_HOME=/workspace/hf",
            "export HUGGINGFACE_HUB_CACHE=/workspace/hf/hub",
            "export TRANSFORMERS_CACHE=/workspace/hf/transformers",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            (
                "python "
                f"{REMOTE_SCRIPT} rollout-evaluate "
                f"--config {REMOTE_CONFIG} "
                f"--gpu-label {shlex.quote(candidate_label)} "
                f"--reference-label {shlex.quote(reference_label)} "
                f"--reference-dir {REMOTE_ROOT}/rollouts/refs/{shlex.quote(reference_label)} "
                f"--output-dir {REMOTE_ROOT}/rollouts/eval/{shlex.quote(direction)}"
            ),
        ]
    )


def remote_quant_reference_command(gpu_label: str, condition: str) -> str:
    return "\n".join(
        [
            "set -euo pipefail",
            f"cd {REMOTE_ROOT}",
            "export HF_HOME=/workspace/hf",
            "export HUGGINGFACE_HUB_CACHE=/workspace/hf/hub",
            "export TRANSFORMERS_CACHE=/workspace/hf/transformers",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            (
                "python "
                f"{REMOTE_SCRIPT} rollout-reference "
                f"--config {REMOTE_CONFIG} "
                f"--gpu-label {shlex.quote(gpu_label)} "
                f"--condition-label {shlex.quote(condition)} "
                f"--output-dir {REMOTE_ROOT}/rollouts/refs/{shlex.quote(condition)}"
            ),
        ]
    )


def remote_quant_evaluate_command(
    gpu_label: str,
    candidate_condition: str,
    reference_condition: str,
    codebook_precision: str | None = None,
) -> str:
    direction = f"{reference_condition}_to_{candidate_condition}"
    codebook_arg = (
        f" --codebook-precision {shlex.quote(codebook_precision)}"
        if codebook_precision
        else ""
    )
    return "\n".join(
        [
            "set -euo pipefail",
            f"cd {REMOTE_ROOT}",
            "export HF_HOME=/workspace/hf",
            "export HUGGINGFACE_HUB_CACHE=/workspace/hf/hub",
            "export TRANSFORMERS_CACHE=/workspace/hf/transformers",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            (
                "python "
                f"{REMOTE_SCRIPT} rollout-evaluate "
                f"--config {REMOTE_CONFIG} "
                f"--gpu-label {shlex.quote(gpu_label)} "
                f"--condition-label {shlex.quote(candidate_condition)} "
                f"--reference-label {shlex.quote(reference_condition)} "
                f"--reference-dir {REMOTE_ROOT}/rollouts/refs/{shlex.quote(reference_condition)} "
                f"--output-dir {REMOTE_ROOT}/rollouts/eval/{shlex.quote(direction)}"
                f"{codebook_arg}"
            ),
        ]
    )
