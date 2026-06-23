from __future__ import annotations

import torch

from gpu_noise.codebook import (
    FP4_CODEBOOK_BLOCK_SIZE,
    int64_safe_qmax,
    nearest_fp4_e2m1_codes,
    quantize_nvfp4_e4m3_scales,
    quantize_fp16_codebook_rows,
    quantize_fp4_e2m1_codebook_rows,
    quantize_fp8_e4m3_codebook_rows,
)


def _codebook_product(codes_a: torch.Tensor, scales_a: torch.Tensor, codes_b: torch.Tensor, scales_b: torch.Tensor) -> torch.Tensor:
    accum = codes_a.to(torch.int64) @ codes_b.to(torch.int64).t()
    return accum.float() * scales_a.reshape(-1, 1) * scales_b.reshape(1, -1)


def _dequantize_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return codes.float() * scales.reshape(-1, 1)


def _dequantize_fp4_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(codes, dtype=torch.float32)
    for block_idx in range(scales.shape[1]):
        start = block_idx * FP4_CODEBOOK_BLOCK_SIZE
        end = min(start + FP4_CODEBOOK_BLOCK_SIZE, codes.shape[1])
        output[:, start:end] = codes[:, start:end].float() * scales[:, block_idx : block_idx + 1]
    return output


def _block_scaled_codebook_product(
    codes_a: torch.Tensor,
    scales_a: torch.Tensor,
    codes_b: torch.Tensor,
    scales_b: torch.Tensor,
) -> torch.Tensor:
    output = torch.zeros((codes_a.shape[0], codes_b.shape[0]), dtype=torch.float32)
    for block_idx in range(scales_a.shape[1]):
        start = block_idx * FP4_CODEBOOK_BLOCK_SIZE
        end = min(start + FP4_CODEBOOK_BLOCK_SIZE, codes_a.shape[1])
        accum = codes_a[:, start:end].to(torch.int64) @ codes_b[:, start:end].to(torch.int64).t()
        output += accum.float() * scales_a[:, block_idx : block_idx + 1] * scales_b[:, block_idx].reshape(1, -1)
    return output


def test_fp8_codebook_reconstructs_dequantized_e4m3_product() -> None:
    torch.manual_seed(123)
    activations = torch.randn(5, 19) * 3.0
    weights = torch.randn(7, 19) * 2.0

    x_codes, x_scales = quantize_fp8_e4m3_codebook_rows(activations)
    w_codes, w_scales = quantize_fp8_e4m3_codebook_rows(weights)

    integer_path = _codebook_product(x_codes, x_scales, w_codes, w_scales)
    dequantized_path = _dequantize_rows(x_codes, x_scales) @ _dequantize_rows(w_codes, w_scales).t()

    torch.testing.assert_close(integer_path, dequantized_path, rtol=1e-5, atol=1e-5)


def test_fp16_codebook_reconstructs_dequantized_integer_product() -> None:
    torch.manual_seed(456)
    activations = torch.randn(4, 23) * 0.25
    weights = torch.randn(6, 23) * 0.5
    qmax = int64_safe_qmax(activations.shape[1])

    x_codes, x_scales = quantize_fp16_codebook_rows(activations, qmax)
    w_codes, w_scales = quantize_fp16_codebook_rows(weights, qmax)

    integer_path = _codebook_product(x_codes, x_scales, w_codes, w_scales)
    dequantized_path = _dequantize_rows(x_codes, x_scales) @ _dequantize_rows(w_codes, w_scales).t()

    torch.testing.assert_close(integer_path, dequantized_path, rtol=1e-5, atol=1e-5)


def test_fp4_codebook_reconstructs_block_scaled_e2m1_product() -> None:
    torch.manual_seed(789)
    activations = torch.randn(3, 37) * 4.0
    weights = torch.randn(5, 37) * 1.5

    x_codes, x_scales = quantize_fp4_e2m1_codebook_rows(activations)
    w_codes, w_scales = quantize_fp4_e2m1_codebook_rows(weights)

    integer_path = _block_scaled_codebook_product(x_codes, x_scales, w_codes, w_scales)
    dequantized_path = _dequantize_fp4_rows(x_codes, x_scales) @ _dequantize_fp4_rows(w_codes, w_scales).t()

    torch.testing.assert_close(integer_path, dequantized_path, rtol=1e-5, atol=1e-5)


def test_fp4_block_scales_are_quantized_through_e4m3_tensor_scale() -> None:
    scales = torch.tensor([[1.0e-4, 1.0e-3, 1.0e-2], [0.2, 0.4, 1.25]], dtype=torch.float32)

    quantized = quantize_nvfp4_e4m3_scales(scales)
    tensor_scale = torch.clamp(scales.amax() / 448.0, min=1e-12)
    expected = (scales / tensor_scale).to(torch.float8_e4m3fn).float() * tensor_scale

    torch.testing.assert_close(quantized, expected, rtol=1e-6, atol=1e-8)


def test_fp4_nearest_codebook_uses_e2m1_values_scaled_by_two() -> None:
    values = torch.tensor(
        [-7.0, -6.0, -5.1, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.1, 6.0, 7.0],
        dtype=torch.float32,
    )
    expected = torch.tensor(
        [-12, -12, -12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 12, 12],
        dtype=torch.int32,
    )

    torch.testing.assert_close(nearest_fp4_e2m1_codes(values), expected)
