# GPU Precision Noise

This repo runs Vast.ai experiments that compare language-model behavior across GPU types and precision modes. It generates teacher-forced reference tokens, scores those tokens under candidate conditions, and reports:

- top1 agreement with the teacher token
- raw teacher-forced surprisal in bits/token
- added bits/token over the teacher row's self-surprisal

The main entrypoint is:

```bash
python scripts/precision_matrix.py
```

## Guarantees

Fake quantization is intentionally not supported. Tensor-core precisions must use real GPU quantized operations and profiler-verified kernels. If a requested precision cannot be verified on the selected hardware/software stack, the run should fail rather than emulate it in higher precision.

FP8 uses PyTorch `torch._scaled_mm` by default and must show float8 scaled GEMM activity. FP4 uses Transformer Engine NVFP4 on Blackwell and disables stochastic rounding, random Hadamard transforms, and 2D weight quantization so the teacher and codebook student both use deterministic 1D NVFP4 blocks. The FP4 codebook uses 16-value E2M1 blocks with E4M3-quantized block scales and an FP32 tensor scale.

`int32` is a codebook integer student. When a teacher row is scored against `int32`, the scorer builds the codebook approximation for that row's precision (`fp16`, `fp8-e4m3`, or `fp4-e2m1`). It uses integer operands, Triton integer GEMM with int64 accumulation, and deterministic rescaling. It is not a generic fallback integer path, and the integer student itself is not required to use tensor cores.

## Setup

```bash
python -m pip install vastai
export VAST_API_KEY='replace-with-your-key'
vastai create ssh-key ~/.ssh/id_ed25519.pub
```

## Run A Matrix

Dry-run the plan:

```bash
python scripts/precision_matrix.py matrix \
  --gpu-types BLACKWELL \
  --platform-query 'BLACKWELL=compute_cap>=1200 gpu_ram>=32 num_gpus=1 rentable=true verified=true direct_port_count>=1 disk_space>=120 inet_down>=500 cuda_vers>=13.0' \
  --reference-precisions fp16 fp8-e4m3 fp4-e2m1 \
  --score-precisions fp16 fp8-e4m3 fp4-e2m1 int32 \
  --dry-run
```

Run it:

```bash
python scripts/precision_matrix.py matrix \
  --gpu-types BLACKWELL \
  --platform-query 'BLACKWELL=compute_cap>=1200 gpu_ram>=32 num_gpus=1 rentable=true verified=true direct_port_count>=1 disk_space>=120 inet_down>=500 cuda_vers>=13.0' \
  --reference-precisions fp16 fp8-e4m3 fp4-e2m1 \
  --score-precisions fp16 fp8-e4m3 fp4-e2m1 int32 \
  --image nvcr.io/nvidia/pytorch:26.05-py3 \
  --no-upgrade-transformer-engine \
  --batch-size 16 \
  --num-samples 64 \
  --context-length 128 \
  --rollout-steps 16
```

Use WildChat prompts for longer, real-prompt runs:

```bash
python scripts/precision_matrix.py matrix \
  --model-suite all \
  --prompt-source wildchat \
  --prompt-dataset allenai/WildChat \
  --prompt-mode first-user \
  --context-length 512 \
  --num-samples 128 \
  --rollout-steps 16 \
  --use-kv-cache
```

WildChat records are tokenized one prompt at a time. A prompt is used only if
it has at least `--context-length` tokens and does not exceed the tokenizer's
finite model max length. The exact selected prompt records are saved under
`refs/<condition>/context_sources/*.json`.

The built-in larger-model suite is:

```bash
python scripts/precision_matrix.py matrix --model-suite large ...
```

You can also pass explicit model IDs with `--models`.

## Outputs

```text
runs/<run-id>/
  config.json
  refs/<GPU>__<precision>/tokens/*.npz
  eval/<reference-condition>_to_<scorer-condition>/comparisons/*.npz
  surprisal_matrix/
    corrected_rollout_top1.json
    *_corrected_top1_agreement.csv
    *_teacher_forced_surprisal_bits.csv
    *_teacher_forced_surprisal_delta_bits.csv
```

`*_teacher_forced_surprisal_bits.csv` is raw cross-surprisal:

```text
-log2 p_column(row_token | row-forced prefix)
```

It includes the teacher row's ordinary next-token entropy. The added bits/token over self-surprisal are in `*_teacher_forced_surprisal_delta_bits.csv`, and only when the matching self scorer column is present.

## Resume Scoring

To score existing reference-token directories without regenerating them:

```bash
python scripts/precision_matrix.py score-existing \
  --reference-root runs/<run-id>/refs \
  --gpu-types BLACKWELL \
  --reference-precisions fp16 fp8-e4m3 fp4-e2m1 \
  --score-precisions fp16 fp8-e4m3 fp4-e2m1 int32
```

Instances are destroyed after each run by default. Use `--keep-instances` only for debugging a failed remote run.
