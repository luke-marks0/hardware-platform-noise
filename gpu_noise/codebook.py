from __future__ import annotations

import math
from typing import Any

from .constants import (
    FP4_CODEBOOK_BLOCK_SIZE,
    FP4_E2M1_CODE_SCALE,
    FP4_E2M1_MAX,
    FP8_E4M3_CODE_SCALE,
    FP8_E4M3_MAX,
    INT32_MAX,
    INT64_ACCUM_LIMIT,
)
from .utils import normalize_precision_name


_CODEBOOK_INT_KERNEL = None
_CODEBOOK_BLOCK_SCALED_INT_KERNEL = None
_ACTIVE_CODEBOOK_INT_PROBE = None


def int64_safe_qmax(k_size: int) -> int:
    return min(INT32_MAX, int(math.sqrt(INT64_ACCUM_LIMIT / max(k_size, 1))))


def nearest_fp4_e2m1_codes(values: Any) -> Any:
    import torch

    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=values.device,
        dtype=torch.float32,
    )
    codes = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], device=values.device, dtype=torch.int32)
    signs = torch.sign(values)
    abs_values = values.abs().float()
    nearest = torch.argmin((abs_values.unsqueeze(-1) - levels).abs(), dim=-1)
    return codes[nearest] * signs.to(torch.int32)


def quantize_fp8_e4m3_codebook_rows(tensor: Any) -> tuple[Any, Any]:
    import torch

    rows = tensor.float().reshape(-1, tensor.shape[-1]).contiguous()
    amax = rows.detach().abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(amax / FP8_E4M3_MAX, min=1e-12)
    q_fp8 = torch.clamp(rows / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    codes = (q_fp8.float() * FP8_E4M3_CODE_SCALE).round().to(torch.int32)
    return codes.contiguous(), (scale / FP8_E4M3_CODE_SCALE).contiguous()


def quantize_fp16_codebook_rows(tensor: Any, qmax: int) -> tuple[Any, Any]:
    import torch

    rows = tensor.to(torch.float16).float().reshape(-1, tensor.shape[-1]).contiguous()
    amax = rows.detach().abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(amax / float(qmax), min=1e-12)
    codes = torch.clamp(torch.round(rows / scale), -qmax, qmax).to(torch.int32)
    return codes.contiguous(), scale.contiguous()


def quantize_nvfp4_e4m3_scales(scales: Any) -> Any:
    import torch

    scale_f32 = torch.clamp(scales.float(), min=1e-12)
    tensor_scale = torch.clamp(scale_f32.detach().amax() / FP8_E4M3_MAX, min=1e-12)
    e4m3_scales = torch.clamp(
        scale_f32 / tensor_scale,
        min=0.0,
        max=FP8_E4M3_MAX,
    ).to(torch.float8_e4m3fn)
    return torch.clamp(e4m3_scales.float() * tensor_scale, min=1e-12)


def quantize_fp4_e2m1_codebook_rows(
    tensor: Any,
    *,
    block_size: int = FP4_CODEBOOK_BLOCK_SIZE,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    rows = tensor.float().reshape(-1, tensor.shape[-1]).contiguous()
    row_count, k_size = rows.shape
    padded_k = ((k_size + block_size - 1) // block_size) * block_size
    if padded_k != k_size:
        rows = F.pad(rows, (0, padded_k - k_size))
    blocks = rows.reshape(row_count, padded_k // block_size, block_size)
    amax = blocks.detach().abs().amax(dim=2, keepdim=True)
    scale = quantize_nvfp4_e4m3_scales(amax / FP4_E2M1_MAX)
    scaled = torch.clamp(blocks / scale, -FP4_E2M1_MAX, FP4_E2M1_MAX)
    codes = nearest_fp4_e2m1_codes(scaled).reshape(row_count, padded_k)
    return (
        codes[:, :k_size].contiguous(),
        (scale.squeeze(2) / FP4_E2M1_CODE_SCALE).contiguous(),
    )


def quantize_codebook_rows(
    tensor: Any,
    *,
    codebook_precision: str,
    qmax: int,
) -> tuple[Any, Any]:
    if codebook_precision == "fp8-e4m3":
        return quantize_fp8_e4m3_codebook_rows(tensor)
    if codebook_precision == "fp4-e2m1":
        return quantize_fp4_e2m1_codebook_rows(tensor)
    if codebook_precision == "fp16":
        return quantize_fp16_codebook_rows(tensor, qmax)
    raise RuntimeError(f"Unsupported codebook precision: {codebook_precision}")


class CodebookIntKernelProbe:
    def __init__(self) -> None:
        self.count = 0

    def __enter__(self) -> "CodebookIntKernelProbe":
        global _ACTIVE_CODEBOOK_INT_PROBE
        _ACTIVE_CODEBOOK_INT_PROBE = self
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        global _ACTIVE_CODEBOOK_INT_PROBE
        _ACTIVE_CODEBOOK_INT_PROBE = None


def codebook_int32_matmul_kernel() -> Any:
    global _CODEBOOK_INT_KERNEL
    if _CODEBOOK_INT_KERNEL is not None:
        return _CODEBOOK_INT_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _codebook_int32_matmul_kernel(
        a_ptr,
        b_ptr,
        x_scale_ptr,
        w_scale_ptr,
        out_ptr,
        m_size: tl.constexpr,
        n_size: tl.constexpr,
        k_size: tl.constexpr,
        block_m: tl.constexpr,
        block_n: tl.constexpr,
        block_k: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * block_m + tl.arange(0, block_m)
        offs_n = pid_n * block_n + tl.arange(0, block_n)
        accum = tl.zeros((block_m, block_n), dtype=tl.int64)

        for k0 in range(0, k_size, block_k):
            for kk in range(0, block_k):
                k = k0 + kk
                a = tl.load(
                    a_ptr + offs_m * k_size + k,
                    mask=(offs_m < m_size) & (k < k_size),
                    other=0,
                ).to(tl.int64)
                b = tl.load(
                    b_ptr + k * n_size + offs_n,
                    mask=(k < k_size) & (offs_n < n_size),
                    other=0,
                ).to(tl.int64)
                accum += a[:, None] * b[None, :]

        x_scale = tl.load(x_scale_ptr + offs_m, mask=offs_m < m_size, other=0.0).to(
            tl.float32
        )
        w_scale = tl.load(w_scale_ptr + offs_n, mask=offs_n < n_size, other=0.0).to(
            tl.float32
        )
        out = accum.to(tl.float32) * x_scale[:, None] * w_scale[None, :]
        tl.store(
            out_ptr + offs_m[:, None] * n_size + offs_n[None, :],
            out,
            mask=(offs_m[:, None] < m_size) & (offs_n[None, :] < n_size),
        )

    _CODEBOOK_INT_KERNEL = _codebook_int32_matmul_kernel
    return _CODEBOOK_INT_KERNEL


def codebook_block_scaled_int32_matmul_kernel() -> Any:
    global _CODEBOOK_BLOCK_SCALED_INT_KERNEL
    if _CODEBOOK_BLOCK_SCALED_INT_KERNEL is not None:
        return _CODEBOOK_BLOCK_SCALED_INT_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _codebook_block_scaled_int32_matmul_kernel(
        a_ptr,
        b_ptr,
        x_scale_ptr,
        w_scale_ptr,
        out_ptr,
        m_size: tl.constexpr,
        n_size: tl.constexpr,
        k_size: tl.constexpr,
        num_scale_blocks: tl.constexpr,
        scale_block_k: tl.constexpr,
        block_m: tl.constexpr,
        block_n: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * block_m + tl.arange(0, block_m)
        offs_n = pid_n * block_n + tl.arange(0, block_n)
        out_accum = tl.zeros((block_m, block_n), dtype=tl.float32)

        for block_idx in range(0, num_scale_blocks):
            accum = tl.zeros((block_m, block_n), dtype=tl.int64)
            block_start = block_idx * scale_block_k
            for kk in range(0, scale_block_k):
                k = block_start + kk
                a = tl.load(
                    a_ptr + offs_m * k_size + k,
                    mask=(offs_m < m_size) & (k < k_size),
                    other=0,
                ).to(tl.int64)
                b = tl.load(
                    b_ptr + k * n_size + offs_n,
                    mask=(k < k_size) & (offs_n < n_size),
                    other=0,
                ).to(tl.int64)
                accum += a[:, None] * b[None, :]
            x_scale = tl.load(
                x_scale_ptr + offs_m * num_scale_blocks + block_idx,
                mask=offs_m < m_size,
                other=0.0,
            ).to(tl.float32)
            w_scale = tl.load(
                w_scale_ptr + block_idx * n_size + offs_n,
                mask=offs_n < n_size,
                other=0.0,
            ).to(tl.float32)
            out_accum += accum.to(tl.float32) * x_scale[:, None] * w_scale[None, :]

        tl.store(
            out_ptr + offs_m[:, None] * n_size + offs_n[None, :],
            out_accum,
            mask=(offs_m[:, None] < m_size) & (offs_n[None, :] < n_size),
        )

    _CODEBOOK_BLOCK_SCALED_INT_KERNEL = _codebook_block_scaled_int32_matmul_kernel
    return _CODEBOOK_BLOCK_SCALED_INT_KERNEL


def codebook_int32_matmul(activations: Any, weight_t: Any, x_scale: Any, w_scale: Any) -> Any:
    import torch
    import triton

    if activations.dtype != torch.int32 or weight_t.dtype != torch.int32:
        raise RuntimeError("Codebook matmul received non-int32 operands.")
    m_size, k_size = activations.shape
    k2, n_size = weight_t.shape
    if k_size != k2:
        raise RuntimeError(f"Codebook matmul shape mismatch: {activations.shape} @ {weight_t.shape}")
    out = torch.empty((m_size, n_size), device=activations.device, dtype=torch.float32)
    if _ACTIVE_CODEBOOK_INT_PROBE is not None:
        _ACTIVE_CODEBOOK_INT_PROBE.count += 1
    kernel = codebook_int32_matmul_kernel()
    kernel[(triton.cdiv(m_size, 16), triton.cdiv(n_size, 16))](
        activations,
        weight_t,
        x_scale.reshape(-1),
        w_scale.reshape(-1),
        out,
        m_size,
        n_size,
        k_size,
        block_m=16,
        block_n=16,
        block_k=32,
        num_warps=4,
    )
    return out


def codebook_block_scaled_int32_matmul(
    activations: Any,
    weight_t: Any,
    x_scales: Any,
    w_scales: Any,
    *,
    block_size: int = FP4_CODEBOOK_BLOCK_SIZE,
) -> Any:
    import torch
    import triton

    if activations.dtype != torch.int32 or weight_t.dtype != torch.int32:
        raise RuntimeError("Block-scaled codebook matmul received non-int32 operands.")
    m_size, k_size = activations.shape
    k2, n_size = weight_t.shape
    if k_size != k2:
        raise RuntimeError(
            f"Block-scaled codebook shape mismatch: {activations.shape} @ {weight_t.shape}"
        )
    num_scale_blocks = (k_size + block_size - 1) // block_size
    out = torch.empty((m_size, n_size), device=activations.device, dtype=torch.float32)
    if _ACTIVE_CODEBOOK_INT_PROBE is not None:
        _ACTIVE_CODEBOOK_INT_PROBE.count += 1
    kernel = codebook_block_scaled_int32_matmul_kernel()
    kernel[(triton.cdiv(m_size, 16), triton.cdiv(n_size, 16))](
        activations,
        weight_t,
        x_scales.contiguous(),
        w_scales.contiguous(),
        out,
        m_size,
        n_size,
        k_size,
        num_scale_blocks,
        block_size,
        block_m=16,
        block_n=16,
        num_warps=4,
    )
    return out


def make_codebook_linear_class(codebook_precision: str) -> Any:
    import torch

    codebook_precision = normalize_precision_name(codebook_precision)

    class CodebookLinear(torch.nn.Module):
        def __init__(self, source: Any, *, dtype: Any, device: Any) -> None:
            super().__init__()
            self.in_features = source.in_features
            self.out_features = source.out_features
            self.out_dtype = dtype
            self.codebook_precision = codebook_precision
            self.qmax = int64_safe_qmax(source.in_features)
            weight = source.weight.detach().to(device=device, dtype=dtype).contiguous()
            weight_codes, weight_scales = quantize_codebook_rows(
                weight,
                codebook_precision=codebook_precision,
                qmax=self.qmax,
            )
            self.register_buffer("weight_t_codes", weight_codes.t().contiguous(), persistent=True)
            if codebook_precision == "fp4-e2m1":
                self.register_buffer(
                    "weight_scales",
                    weight_scales.t().contiguous(),
                    persistent=True,
                )
            else:
                self.register_buffer("weight_scales", weight_scales.reshape(1, -1), persistent=True)
            if source.bias is None:
                self.bias = None
            else:
                self.bias = torch.nn.Parameter(
                    source.bias.detach().to(device=device, dtype=dtype).clone()
                )

        def forward(self, input_tensor: Any) -> Any:
            original_shape = input_tensor.shape
            x = input_tensor.reshape(-1, self.in_features).contiguous()
            x_codes, x_scales = quantize_codebook_rows(
                x,
                codebook_precision=self.codebook_precision,
                qmax=self.qmax,
            )
            if self.codebook_precision == "fp4-e2m1":
                out = codebook_block_scaled_int32_matmul(
                    x_codes,
                    self.weight_t_codes,
                    x_scales,
                    self.weight_scales,
                    block_size=FP4_CODEBOOK_BLOCK_SIZE,
                )
            else:
                out = codebook_int32_matmul(
                    x_codes,
                    self.weight_t_codes,
                    x_scales,
                    self.weight_scales,
                )
            if self.bias is not None:
                out = out + self.bias.float()
            return out.to(self.out_dtype).reshape(*original_shape[:-1], self.out_features)

    return CodebookLinear


def replace_linears_with_codebook(
    module: Any,
    *,
    dtype: Any,
    device: Any,
    codebook_precision: str,
    linear_cls: Any | None = None,
) -> int:
    import torch

    if linear_cls is None:
        linear_cls = make_codebook_linear_class(codebook_precision)
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, linear_cls(child, dtype=dtype, device=device))
            replaced += 1
        else:
            replaced += replace_linears_with_codebook(
                child,
                dtype=dtype,
                device=device,
                codebook_precision=codebook_precision,
                linear_cls=linear_cls,
            )
    return replaced
