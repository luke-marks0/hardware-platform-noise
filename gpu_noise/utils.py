from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from .constants import (
    FP4_E2M1_PRECISIONS,
    FP8_E4M3_PRECISIONS,
    FP8_E5M2_PRECISIONS,
    INT32_PRECISIONS,
    MODEL_SUITES,
    NATIVE_PRECISIONS,
    SUPPORTED_PRECISIONS,
)


def eprint(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def slugify(value: str) -> str:
    value = value.strip().replace("/", "__")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_") or "model"


def now_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_utc")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_json_loose(text: str) -> Any:
    text = text.strip()
    if not text:
        raise ValueError("empty JSON output")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(1))


def normalize_model_args(values: list[str] | None, *, suite: str = "default") -> list[str]:
    if not values:
        if suite not in MODEL_SUITES:
            raise SystemExit(
                f"Unknown model suite {suite!r}. Known suites: {', '.join(MODEL_SUITES)}"
            )
        return list(MODEL_SUITES[suite])
    models: list[str] = []
    for value in values:
        models.extend(part.strip() for part in value.split(",") if part.strip())
    if not models:
        raise SystemExit("No models were provided.")
    return models


def normalize_precision_name(value: str) -> str:
    lowered = value.strip().lower().replace("_", "-")
    if lowered in FP8_E4M3_PRECISIONS:
        return "fp8-e4m3"
    if lowered in FP8_E5M2_PRECISIONS:
        return "fp8-e5m2"
    if lowered in FP4_E2M1_PRECISIONS:
        return "fp4-e2m1"
    if lowered in INT32_PRECISIONS:
        return "int32"
    if lowered in {"bf16", "bfloat16"}:
        return "bf16"
    if lowered in {"fp16", "float16"}:
        return "fp16"
    if lowered in {"fp32", "float32"}:
        return "fp32"
    if lowered == "tf32":
        return "tf32"
    raise SystemExit(
        f"Unsupported precision {value!r}. Supported values: {', '.join(SUPPORTED_PRECISIONS)}"
    )


def normalize_precision_args(values: list[str] | None) -> list[str]:
    if not values:
        return ["fp8-e4m3"]
    precisions: list[str] = []
    for value in values:
        precisions.extend(
            normalize_precision_name(part)
            for part in value.split(",")
            if part.strip()
        )
    deduped = list(dict.fromkeys(precisions))
    if not deduped:
        raise SystemExit("No precisions were provided.")
    return deduped


def infer_precision_from_config(config: dict[str, Any]) -> str:
    if config.get("precision"):
        return normalize_precision_name(str(config["precision"]))
    fp8_format = str(config.get("fp8_format", "E4M3")).upper()
    if fp8_format == "E5M2":
        return "fp8-e5m2"
    return "fp8-e4m3"


def fp8_format_for_precision(precision: str) -> str:
    if precision == "fp8-e5m2":
        return "E5M2"
    return "E4M3"


def is_fp8_precision(precision: str) -> bool:
    return precision in {"fp8-e4m3", "fp8-e5m2"}


def is_fp4_precision(precision: str) -> bool:
    return precision == "fp4-e2m1"


def is_int32_precision(precision: str) -> bool:
    return precision == "int32"


def backend_for_precision(precision: str, config: dict[str, Any]) -> str:
    if is_fp8_precision(precision):
        return config.get("fp8_backend", "torch-scaled-mm")
    if is_fp4_precision(precision):
        return "transformer-engine"
    if is_int32_precision(precision):
        return "codebook-int32"
    return "native"


def condition_label(gpu_label: str, precision: str) -> str:
    return f"{slugify(gpu_label)}__{slugify(normalize_precision_name(precision))}"


def condition_specs(gpu_labels: list[str], precisions: list[str]) -> list[dict[str, str]]:
    return [
        {
            "label": condition_label(gpu_label, precision),
            "gpu_label": gpu_label,
            "precision": precision,
        }
        for gpu_label in gpu_labels
        for precision in precisions
    ]


def dedupe_conditions(conditions: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    deduped: dict[str, dict[str, str]] = {}
    for condition in conditions:
        deduped.setdefault(condition["label"], dict(condition))
    return list(deduped.values())


def condition_by_label(config: dict[str, Any], label: str) -> dict[str, Any] | None:
    for condition in config.get("conditions", []):
        if condition.get("label") == label:
            return condition
    return None


def config_for_condition(config: dict[str, Any], label: str | None) -> dict[str, Any]:
    if not label:
        return dict(config)
    condition = condition_by_label(config, label)
    if condition is None:
        return dict(config)
    precision = normalize_precision_name(str(condition["precision"]))
    scoped = dict(config)
    scoped["precision"] = precision
    scoped["condition_label"] = label
    scoped["condition"] = dict(condition)
    scoped["fp8_format"] = fp8_format_for_precision(precision)
    scoped["fp8_backend"] = backend_for_precision(precision, config)
    return scoped


def import_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("This command requires numpy. Install it with: python -m pip install numpy") from exc
    return np
