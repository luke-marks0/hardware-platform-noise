from __future__ import annotations

import random
from contextlib import contextmanager, nullcontext
from typing import Any, Iterable

from .codebook import CodebookIntKernelProbe, replace_linears_with_codebook
from .constants import (
    BASE_PROMPTS,
    CODEBOOK_INT_MARKERS,
    CUBLASLT_GEMM_MARKERS,
    FP4_PRECISION_MARKERS,
    FP8_PRECISION_MARKERS,
    INTEGER_PRECISION_MARKERS,
    SCALED_MM_MARKERS,
    TENSOR_CORE_KERNEL_MARKERS,
)
from .utils import (
    backend_for_precision,
    fp8_format_for_precision,
    import_numpy,
    infer_precision_from_config,
    is_fp4_precision,
    is_fp8_precision,
    is_int32_precision,
    normalize_precision_name,
)


def build_eval_contexts(
    tokenizer: Any,
    *,
    num_samples: int,
    context_length: int,
    seed: int,
    prompt_records: list[dict[str, Any]] | None = None,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    np = import_numpy()
    if prompt_records is not None:
        return build_prompt_record_contexts(
            tokenizer,
            prompt_records=prompt_records,
            num_samples=num_samples,
            context_length=context_length,
            seed=seed,
        )

    text = "\n\n".join(BASE_PROMPTS)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < context_length + 2:
        raise RuntimeError(
            f"Tokenizer produced only {len(ids)} tokens from built-in prompts; "
            f"context_length={context_length} is too large."
        )
    rng = random.Random(seed)
    while len(ids) < num_samples + context_length + 1:
        ids.extend(rng.sample(ids, k=min(len(ids), max(1, context_length))))
    max_start = len(ids) - context_length
    starts = np.linspace(0, max_start, num_samples, dtype=np.int64).tolist()
    contexts = [ids[start : start + context_length] for start in starts]
    sources = [
        {
            "source": "builtin",
            "id": f"builtin-window-{index}",
            "context_start": int(start),
            "context_length": context_length,
        }
        for index, start in enumerate(starts)
    ]
    return contexts, sources


def finite_tokenizer_max_length(tokenizer: Any) -> int | None:
    value = getattr(tokenizer, "model_max_length", None)
    try:
        max_length = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if max_length <= 0 or max_length > 1_000_000:
        return None
    return max_length


def encode_prompt_ids(tokenizer: Any, text: str) -> list[int]:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        return list(backend.encode(text, add_special_tokens=False).ids)
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_prompt_record_contexts(
    tokenizer: Any,
    *,
    prompt_records: list[dict[str, Any]],
    num_samples: int,
    context_length: int,
    seed: int,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    tokenizer_max_length = finite_tokenizer_max_length(tokenizer)
    contexts: list[list[int]] = []
    sources: list[dict[str, Any]] = []
    too_short = 0
    too_long = 0

    for prompt_index, record in enumerate(prompt_records):
        text = str(record.get("text") or "").strip()
        if not text:
            too_short += 1
            continue
        ids = encode_prompt_ids(tokenizer, text)
        token_count = len(ids)
        if token_count < context_length:
            too_short += 1
            continue
        if tokenizer_max_length is not None and token_count > tokenizer_max_length:
            too_long += 1
            continue
        max_start = token_count - context_length
        context_start = rng.randint(0, max_start) if max_start else 0
        context = ids[context_start : context_start + context_length]
        contexts.append(context)
        sources.append(
            {
                **record,
                "prompt_index": prompt_index,
                "prompt_token_count": token_count,
                "tokenizer_max_length": tokenizer_max_length,
                "context_start": context_start,
                "context_length": context_length,
            }
        )
        if len(contexts) >= num_samples:
            return contexts, sources

    raise RuntimeError(
        "Not enough WildChat prompts survived token-length filtering for "
        f"context_length={context_length}: needed {num_samples}, found {len(contexts)}, "
        f"too_short={too_short}, too_long={too_long}, "
        f"prompt_records={len(prompt_records)}. Increase --prompt-count, reduce "
        "--context-length, or use --prompt-mode conversation."
    )


@contextmanager
def te_low_precision_context(te: Any, recipe_value: Any) -> Iterable[None]:
    if hasattr(te, "autocast"):
        with te.autocast(enabled=True, recipe=recipe_value):
            yield
    else:
        with te.fp8_autocast(enabled=True, fp8_recipe=recipe_value):
            yield


def fp8_forward_context(te: Any | None, fp8_recipe: Any | None) -> Any:
    if te is None:
        return nullcontext()
    return te_low_precision_context(te, fp8_recipe)


def make_fp8_recipe(format_name: str) -> Any:
    from transformer_engine.common import recipe

    format_value = getattr(recipe.Format, format_name)
    return recipe.DelayedScaling(margin=0, fp8_format=format_value)


def make_fp4_recipe() -> Any:
    from transformer_engine.common import recipe

    kwargs = {
        "fp4_format": recipe.Format.E2M1,
        "disable_stochastic_rounding": True,
        "disable_rht": True,
        "disable_2d_quantization": True,
    }
    while True:
        try:
            return recipe.NVFP4BlockScaling(**kwargs)
        except TypeError:
            if "disable_2d_quantization" in kwargs:
                kwargs.pop("disable_2d_quantization")
                continue
            if "disable_stochastic_rounding" in kwargs:
                kwargs.pop("disable_stochastic_rounding")
                continue
            if "disable_rht" in kwargs:
                kwargs.pop("disable_rht")
                continue
            return recipe.NVFP4BlockScaling()


def torch_fp8_dtype(format_name: str) -> Any:
    import torch

    if format_name in {"E4M3", "HYBRID"}:
        return torch.float8_e4m3fn
    return torch.float8_e5m2


def quantize_for_scaled_mm(tensor: Any, fp8_dtype: Any) -> tuple[Any, Any]:
    import torch

    fp8_max = torch.finfo(fp8_dtype).max
    tensor_f32 = tensor.float()
    amax = tensor_f32.detach().abs().max()
    scale = torch.clamp(amax / fp8_max, min=1e-12)
    quantized = torch.clamp(tensor_f32 / scale, min=-fp8_max, max=fp8_max).to(fp8_dtype)
    return quantized, scale.reshape(())


def quantize_rows_for_scaled_mm(tensor: Any, fp8_dtype: Any) -> tuple[Any, Any]:
    import torch

    fp8_max = torch.finfo(fp8_dtype).max
    tensor_f32 = tensor.float()
    amax = tensor_f32.detach().abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(amax / fp8_max, min=1e-12)
    quantized = torch.clamp(tensor_f32 / scale, min=-fp8_max, max=fp8_max).to(fp8_dtype)
    return quantized.contiguous(), scale.contiguous()


def scaled_mm_fp8(mat_a: Any, mat_b: Any, scale_a: Any, scale_b: Any, out_dtype: Any) -> Any:
    import torch

    call_attempts = (
        lambda: torch._scaled_mm(
            mat_a,
            mat_b,
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=out_dtype,
        ),
        lambda: torch._scaled_mm(mat_a, mat_b, scale_a, scale_b, out_dtype=out_dtype),
        lambda: torch._scaled_mm(mat_a, mat_b, scale_a, scale_b, None, out_dtype),
    )
    last_error: Exception | None = None
    for attempt in call_attempts:
        try:
            result = attempt()
            return result[0] if isinstance(result, tuple) else result
        except TypeError as exc:
            last_error = exc
    raise RuntimeError(f"Could not call torch._scaled_mm with this PyTorch build: {last_error}")


def make_torch_scaled_mm_linear_class() -> Any:
    import torch

    class TorchScaledMMFP8Linear(torch.nn.Module):
        def __init__(self, source: Any, *, dtype: Any, device: Any, fp8_dtype: Any) -> None:
            super().__init__()
            self.in_features = source.in_features
            self.out_features = source.out_features
            self.fp8_dtype = fp8_dtype
            self.out_dtype = dtype
            self.weight = torch.nn.Parameter(
                source.weight.detach().to(device=device, dtype=dtype).clone()
            )
            if source.bias is None:
                self.bias = None
            else:
                self.bias = torch.nn.Parameter(
                    source.bias.detach().to(device=device, dtype=dtype).clone()
                )

        def forward(self, input_tensor: Any) -> Any:
            original_shape = input_tensor.shape
            x = input_tensor.reshape(-1, self.in_features).contiguous()
            x_fp8, x_scale = quantize_rows_for_scaled_mm(x, self.fp8_dtype)
            w_fp8_row, w_scale = quantize_rows_for_scaled_mm(
                self.weight.contiguous(),
                self.fp8_dtype,
            )
            w_fp8 = w_fp8_row.t()
            out = scaled_mm_fp8(
                x_fp8,
                w_fp8,
                x_scale,
                w_scale.reshape(1, -1),
                self.out_dtype,
            )
            if self.bias is not None:
                out = out + self.bias
            return out.reshape(*original_shape[:-1], self.out_features)

    return TorchScaledMMFP8Linear


def replace_linears_with_torch_scaled_mm(
    module: Any,
    *,
    dtype: Any,
    device: Any,
    fp8_dtype: Any,
    linear_cls: Any | None = None,
) -> int:
    import torch

    if linear_cls is None:
        linear_cls = make_torch_scaled_mm_linear_class()
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(
                module,
                name,
                linear_cls(child, dtype=dtype, device=device, fp8_dtype=fp8_dtype),
            )
            replaced += 1
        else:
            replaced += replace_linears_with_torch_scaled_mm(
                child,
                dtype=dtype,
                device=device,
                fp8_dtype=fp8_dtype,
                linear_cls=linear_cls,
            )
    return replaced


def replace_linears_with_te(module: Any, *, dtype: Any, device: Any) -> int:
    import torch
    import transformer_engine.pytorch as te

    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            bias = child.bias is not None
            try:
                new_child = te.Linear(
                    child.in_features,
                    child.out_features,
                    bias=bias,
                    params_dtype=dtype,
                )
            except TypeError:
                new_child = te.Linear(child.in_features, child.out_features, bias=bias)
            new_child = new_child.to(device=device, dtype=dtype)
            with torch.no_grad():
                new_child.weight.copy_(child.weight.detach().to(device=device, dtype=dtype))
                if bias:
                    new_child.bias.copy_(child.bias.detach().to(device=device, dtype=dtype))
            setattr(module, name, new_child)
            replaced += 1
        else:
            replaced += replace_linears_with_te(child, dtype=dtype, device=device)
    return replaced


def event_names_from_profiler(prof: Any) -> list[str]:
    names = {event.key for event in prof.key_averages() if event.key}
    for event in prof.events():
        name = getattr(event, "name", None)
        if name:
            names.add(str(name))
    return sorted(names)


def markers_seen(events: list[str], markers: tuple[str, ...]) -> list[str]:
    seen = []
    for event in events:
        lowered = event.lower()
        if any(marker in lowered for marker in markers):
            seen.append(event)
    return seen


def profile_fp8_forward(
    model: Any,
    *,
    input_ids: Any,
    attention_mask: Any,
    te: Any | None,
    fp8_recipe: Any | None,
    fp8_backend: str,
    precision: str,
) -> dict[str, Any]:
    import torch
    from torch.profiler import ProfilerActivity, profile

    codebook_probe = CodebookIntKernelProbe() if fp8_backend == "codebook-int32" else nullcontext()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with torch.inference_mode(), fp8_forward_context(te, fp8_recipe), codebook_probe as probe:
            _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits[:, -1, :]
            torch.cuda.synchronize()
    codebook_int_kernel_calls = int(getattr(probe, "count", 0))
    events = event_names_from_profiler(prof)
    fp8_events = markers_seen(events, FP8_PRECISION_MARKERS)
    fp4_events = markers_seen(events, FP4_PRECISION_MARKERS)
    integer_events = markers_seen(events, INTEGER_PRECISION_MARKERS)
    tensor_core_events = markers_seen(events, TENSOR_CORE_KERNEL_MARKERS)
    scaled_mm_events = markers_seen(events, SCALED_MM_MARKERS)
    codebook_int_events = markers_seen(events, CODEBOOK_INT_MARKERS)
    cublaslt_gemm_events = markers_seen(events, CUBLASLT_GEMM_MARKERS)
    if fp8_backend == "torch-scaled-mm":
        verified = bool(scaled_mm_events) and bool(fp8_events) and bool(cublaslt_gemm_events)
    elif is_fp4_precision(precision):
        verified = bool(fp4_events) and bool(tensor_core_events or cublaslt_gemm_events)
    elif fp8_backend == "codebook-int32":
        verified = codebook_int_kernel_calls > 0
    elif fp8_backend == "native":
        verified = bool(cublaslt_gemm_events)
    else:
        verified = bool(fp8_events) and bool(tensor_core_events)
    return {
        "verified": verified,
        "precision": precision,
        "fp8_backend": fp8_backend,
        "fp8_events": fp8_events[:64],
        "fp4_events": fp4_events[:64],
        "integer_events": integer_events[:64],
        "tensor_core_events": tensor_core_events[:64],
        "scaled_mm_events": scaled_mm_events[:64],
        "codebook_int_events": codebook_int_events[:64],
        "codebook_int_kernel_calls": codebook_int_kernel_calls,
        "cublaslt_gemm_events": cublaslt_gemm_events[:64],
        "marker_events": sorted(
            set(
                fp8_events
                + fp4_events
                + integer_events
                + tensor_core_events
                + scaled_mm_events
                + codebook_int_events
                + cublaslt_gemm_events
            )
        )[:64],
        "all_events": events[:512],
    }


def verify_expected_gpu(
    *,
    label: str,
    config: dict[str, Any],
    allow_unverified: bool,
) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the remote container.")
    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    raw_expected = config["platform_specs"][label].get("expected_sm")
    expected = tuple(raw_expected) if raw_expected is not None else None
    metadata = {
        "gpu_name": props.name,
        "capability": list(capability),
        "expected_capability": list(expected) if expected is not None else None,
        "total_memory_gb": round(props.total_memory / (1024**3), 3),
    }
    if expected is not None and capability != expected and not allow_unverified:
        raise RuntimeError(
            f"{label} expected compute capability {expected}, got {capability} "
            f"on {props.name}."
        )
    return metadata


def build_fp8_model(model_name: str, config: dict[str, Any]) -> tuple[Any, Any, int, Any | None, Any | None, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    precision = infer_precision_from_config(config)
    fp8_backend = backend_for_precision(precision, config)
    te = None
    fp8_recipe = None
    if fp8_backend == "transformer-engine":
        import transformer_engine.pytorch as te_module

        te = te_module
        if is_fp4_precision(precision):
            availability = getattr(te, "is_nvfp4_available", None)
            if availability is None:
                raise RuntimeError(
                    "Transformer Engine does not expose is_nvfp4_available(); "
                    "install a Transformer Engine build with real NVFP4 support."
                )
            raw_available = availability()
            available = (
                bool(raw_available[0])
                if isinstance(raw_available, tuple)
                else bool(raw_available)
            )
            reason = ""
            if not available:
                try:
                    _, reason = availability(return_reason=True)
                except TypeError:
                    reason = "no reason reported"
                raise RuntimeError(f"NVFP4 is not available on this stack: {reason}")
            fp8_recipe = make_fp4_recipe()
        else:
            fp8_recipe = make_fp8_recipe(fp8_format_for_precision(precision))

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    codebook_precision = normalize_precision_name(
        str(config.get("codebook_precision", "fp8-e4m3"))
    )
    dtype_by_precision = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
        "tf32": torch.float32,
        "fp8-e4m3": torch.bfloat16,
        "fp8-e5m2": torch.bfloat16,
        "fp4-e2m1": torch.bfloat16,
        "int32": torch.float32,
    }
    model_dtype = (
        dtype_by_precision[codebook_precision]
        if fp8_backend == "codebook-int32"
        else dtype_by_precision[precision]
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    )
    model.eval().to("cuda")
    if fp8_backend == "transformer-engine":
        replaced = replace_linears_with_te(
            model,
            dtype=dtype_by_precision[precision],
            device=torch.device("cuda"),
        )
    elif fp8_backend == "torch-scaled-mm":
        replaced = replace_linears_with_torch_scaled_mm(
            model,
            dtype=dtype_by_precision[precision],
            device=torch.device("cuda"),
            fp8_dtype=torch_fp8_dtype(fp8_format_for_precision(precision)),
        )
    elif fp8_backend == "codebook-int32":
        replaced = replace_linears_with_codebook(
            model,
            dtype=model_dtype,
            device=torch.device("cuda"),
            codebook_precision=codebook_precision,
        )
    elif fp8_backend == "native":
        replaced = 0
    else:
        raise RuntimeError(f"Unknown fp8_backend: {fp8_backend}")
    if (is_fp8_precision(precision) or is_fp4_precision(precision) or is_int32_precision(precision)) and replaced == 0:
        raise RuntimeError(
            f"No torch.nn.Linear modules were replaced in {model_name} for {precision}."
        )
    return tokenizer, model, replaced, te, fp8_recipe, fp8_backend


def configure_remote_torch(seed: int, *, precision: str | None = None) -> None:
    np = import_numpy()
    import torch

    precision = normalize_precision_name(precision) if precision else None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
    torch.backends.cudnn.allow_tf32 = precision == "tf32"
    torch.set_grad_enabled(False)
