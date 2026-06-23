from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

from .metrics import nats_to_bits, token_surprisal_nats
from .modeling import (
    build_eval_contexts,
    build_fp8_model,
    configure_remote_torch,
    fp8_forward_context,
    profile_fp8_forward,
    verify_expected_gpu,
)
from .prompts import load_prompt_records
from .utils import (
    config_for_condition,
    eprint,
    import_numpy,
    infer_precision_from_config,
    normalize_precision_name,
    read_json,
    sha256_file,
    slugify,
    write_json,
)


def collect_rollout_reference(args: argparse.Namespace) -> None:
    np = import_numpy()
    import gc

    import torch

    config = read_json(Path(args.config))
    label = args.gpu_label
    condition = getattr(args, "condition_label", None)
    condition_label_value = condition or label
    config = config_for_condition(config, condition)
    precision = infer_precision_from_config(config)
    output_dir = Path(args.output_dir)
    tokens_dir = output_dir / "tokens"
    meta_dir = output_dir / "metadata"
    kernel_dir = output_dir / "kernel_events"
    contexts_dir = output_dir / "context_sources"
    tokens_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    contexts_dir.mkdir(parents=True, exist_ok=True)

    allow_unverified = bool(config["allow_unverified_tensor_cores"])
    gpu_metadata = verify_expected_gpu(
        label=label,
        config=config,
        allow_unverified=allow_unverified,
    )
    seed = int(config["seed"])
    configure_remote_torch(seed, precision=precision)
    rollout_steps = int(config["rollout_steps"])
    if rollout_steps <= 0:
        raise RuntimeError("rollout_steps must be positive for rollout-reference.")
    use_kv_cache = bool(config.get("use_kv_cache"))
    prompt_records = load_prompt_records(config)
    write_json(output_dir / "prompt_sources.json", {
        "prompt_source": config.get("prompt_source", "builtin"),
        "prompt_dataset": config.get("prompt_dataset"),
        "prompt_split": config.get("prompt_split"),
        "prompt_language": config.get("prompt_language"),
        "prompt_mode": config.get("prompt_mode"),
        "prompt_count": len(prompt_records),
        "records": prompt_records,
    })

    manifest: dict[str, Any] = {
        "gpu_label": label,
        "condition_label": condition_label_value,
        "precision": precision,
        "gpu": gpu_metadata,
        "torch": {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "rollout_steps": rollout_steps,
        "models": {},
    }

    for model_name in config["models"]:
        eprint(f"[{condition_label_value}] generating corrected-rollout reference for {model_name}")
        slug = slugify(model_name)
        tokenizer, model, replaced, te, fp8_recipe, fp8_backend = build_fp8_model(
            model_name,
            config,
        )
        prompt_context_records = (
            prompt_records
            if str(config.get("prompt_source", "builtin")).lower() != "builtin"
            else None
        )
        contexts, context_sources = build_eval_contexts(
            tokenizer,
            num_samples=int(config["num_samples"]),
            context_length=int(config["context_length"]),
            seed=seed,
            prompt_records=prompt_context_records,
        )
        contexts_np = np.asarray(contexts, dtype=np.int64)
        prefix = torch.tensor(contexts_np, dtype=torch.long, device="cuda")

        batch_size = int(config["batch_size"])
        warmup_batches = int(config["warmup_batches"])
        for start in range(0, min(len(contexts), warmup_batches * batch_size), batch_size):
            end = min(start + batch_size, len(contexts))
            with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                _ = model(
                    input_ids=prefix[start:end],
                    attention_mask=torch.ones_like(prefix[start:end]),
                    use_cache=False,
                ).logits[:, -1, :]
        torch.cuda.synchronize()

        profile = profile_fp8_forward(
            model,
            input_ids=prefix[:1],
            attention_mask=torch.ones_like(prefix[:1]),
            te=te,
            fp8_recipe=fp8_recipe,
            fp8_backend=fp8_backend,
            precision=precision,
        )
        if not profile["verified"] and not allow_unverified:
            write_json(kernel_dir / f"{slug}.json", profile)
            raise RuntimeError(
                f"Profiler did not show precision/tensor-core markers for {model_name}. "
                f"Kernel events were written to {kernel_dir / f'{slug}.json'}."
            )

        reference_tokens = np.empty((len(contexts), rollout_steps), dtype=np.int64)
        if use_kv_cache:
            for start in range(0, len(contexts), batch_size):
                end = min(start + batch_size, len(contexts))
                batch_prefix = prefix[start:end]
                attention_mask = torch.ones_like(batch_prefix)
                with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                    outputs = model(
                        input_ids=batch_prefix,
                        attention_mask=attention_mask,
                        use_cache=True,
                    )
                past_key_values = outputs.past_key_values
                logits = outputs.logits[:, -1, :]
                for step in range(rollout_steps):
                    top1 = torch.argmax(logits, dim=-1)
                    reference_tokens[start:end, step] = top1.cpu().numpy()
                    if step == rollout_steps - 1:
                        break
                    next_ids = top1.reshape(-1, 1)
                    attention_mask = torch.cat(
                        [attention_mask, torch.ones_like(next_ids)],
                        dim=1,
                    )
                    with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                        outputs = model(
                            input_ids=next_ids,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            use_cache=True,
                        )
                    past_key_values = outputs.past_key_values
                    logits = outputs.logits[:, -1, :]
        else:
            for step in range(rollout_steps):
                for start in range(0, len(contexts), batch_size):
                    end = min(start + batch_size, len(contexts))
                    batch_prefix = prefix[start:end]
                    with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                        logits = model(
                            input_ids=batch_prefix,
                            attention_mask=torch.ones_like(batch_prefix),
                            use_cache=False,
                        ).logits[:, -1, :]
                    top1 = torch.argmax(logits, dim=-1)
                    reference_tokens[start:end, step] = top1.cpu().numpy()
                next_token = torch.tensor(
                    reference_tokens[:, step],
                    dtype=torch.long,
                    device="cuda",
                ).reshape(-1, 1)
                prefix = torch.cat([prefix, next_token], dim=1)

        token_path = tokens_dir / f"{slug}.npz"
        context_sources_path = contexts_dir / f"{slug}.json"
        np.savez_compressed(
            token_path,
            contexts=contexts_np,
            tokens=reference_tokens,
        )
        write_json(context_sources_path, {
            "model": model_name,
            "slug": slug,
            "num_contexts": len(context_sources),
            "context_length": int(config["context_length"]),
            "prompt_source": config.get("prompt_source", "builtin"),
            "records": context_sources,
        })
        write_json(kernel_dir / f"{slug}.json", profile)
        metadata = {
            "model": model_name,
            "slug": slug,
            "gpu_label": label,
            "condition_label": condition_label_value,
            "precision": precision,
            "num_samples": int(config["num_samples"]),
            "context_length": int(config["context_length"]),
            "rollout_steps": rollout_steps,
            "batch_size": batch_size,
            "use_kv_cache": use_kv_cache,
            "fp8_format": config.get("fp8_format"),
            "fp8_backend": fp8_backend,
            "fp8_recipe": repr(fp8_recipe) if fp8_recipe is not None else None,
            "linear_modules_replaced": replaced,
            "tokens_shape": list(reference_tokens.shape),
            "tokens_dtype": str(reference_tokens.dtype),
            "tokens_sha256": sha256_file(token_path),
            "context_sources_sha256": sha256_file(context_sources_path),
            "kernel_profile_verified": profile["verified"],
            "kernel_profile_marker_events": profile["marker_events"],
        }
        write_json(meta_dir / f"{slug}.json", metadata)
        manifest["models"][model_name] = metadata

        del model, tokenizer, prefix, reference_tokens, contexts_np
        gc.collect()
        torch.cuda.empty_cache()

    write_json(output_dir / "manifest.json", manifest)


def evaluate_rollout_reference(args: argparse.Namespace) -> None:
    np = import_numpy()
    import gc

    import torch

    config = read_json(Path(args.config))
    gpu_label = args.gpu_label
    condition = getattr(args, "condition_label", None)
    candidate_label = condition or args.gpu_label
    config = config_for_condition(config, condition)
    precision = infer_precision_from_config(config)
    codebook_precision = getattr(args, "codebook_precision", None)
    if codebook_precision:
        config["codebook_precision"] = normalize_precision_name(str(codebook_precision))
    reference_label = args.reference_label
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    comparison_dir = output_dir / "comparisons"
    meta_dir = output_dir / "metadata"
    kernel_dir = output_dir / "kernel_events"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    allow_unverified = bool(config["allow_unverified_tensor_cores"])
    gpu_metadata = verify_expected_gpu(
        label=gpu_label,
        config=config,
        allow_unverified=allow_unverified,
    )
    seed = int(config["seed"])
    configure_remote_torch(seed, precision=precision)
    use_kv_cache = bool(config.get("use_kv_cache"))

    manifest: dict[str, Any] = {
        "candidate_label": candidate_label,
        "candidate_gpu_label": gpu_label,
        "precision": precision,
        "codebook_precision": config.get("codebook_precision"),
        "reference_label": reference_label,
        "gpu": gpu_metadata,
        "torch": {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "models": {},
    }

    for model_name in config["models"]:
        eprint(
            f"[{candidate_label}] evaluating corrected rollout "
            f"{reference_label} -> {candidate_label} for {model_name}"
        )
        slug = slugify(model_name)
        ref_path = reference_dir / "tokens" / f"{slug}.npz"
        if not ref_path.exists():
            raise RuntimeError(f"Missing reference rollout tokens: {ref_path}")
        ref_data = np.load(ref_path)
        contexts_np = ref_data["contexts"].astype(np.int64, copy=False)
        reference_tokens = ref_data["tokens"].astype(np.int64, copy=False)
        if reference_tokens.ndim != 2:
            raise RuntimeError(f"{ref_path} has invalid token shape {reference_tokens.shape}")

        _, model, replaced, te, fp8_recipe, fp8_backend = build_fp8_model(
            model_name,
            config,
        )
        prefix = torch.tensor(contexts_np, dtype=torch.long, device="cuda")
        batch_size = int(config["batch_size"])
        warmup_batches = int(config["warmup_batches"])
        for start in range(0, min(prefix.shape[0], warmup_batches * batch_size), batch_size):
            end = min(start + batch_size, prefix.shape[0])
            with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                _ = model(
                    input_ids=prefix[start:end],
                    attention_mask=torch.ones_like(prefix[start:end]),
                    use_cache=False,
                ).logits[:, -1, :]
        torch.cuda.synchronize()

        profile = profile_fp8_forward(
            model,
            input_ids=prefix[:1],
            attention_mask=torch.ones_like(prefix[:1]),
            te=te,
            fp8_recipe=fp8_recipe,
            fp8_backend=fp8_backend,
            precision=precision,
        )
        if not profile["verified"] and not allow_unverified:
            write_json(kernel_dir / f"{slug}.json", profile)
            raise RuntimeError(
                f"Profiler did not show precision/tensor-core markers for {model_name}. "
                f"Kernel events were written to {kernel_dir / f'{slug}.json'}."
            )

        candidate_tokens = np.empty_like(reference_tokens)
        matches = np.empty(reference_tokens.shape, dtype=np.bool_)
        surprisals_nats = np.empty(reference_tokens.shape, dtype=np.float32)
        if use_kv_cache:
            for start in range(0, prefix.shape[0], batch_size):
                end = min(start + batch_size, prefix.shape[0])
                batch_prefix = prefix[start:end]
                attention_mask = torch.ones_like(batch_prefix)
                with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                    outputs = model(
                        input_ids=batch_prefix,
                        attention_mask=attention_mask,
                        use_cache=True,
                    )
                past_key_values = outputs.past_key_values
                logits = outputs.logits[:, -1, :]
                for step in range(reference_tokens.shape[1]):
                    target = torch.tensor(
                        reference_tokens[start:end, step],
                        dtype=torch.long,
                        device="cuda",
                    )
                    top1_tensor = torch.argmax(logits, dim=-1)
                    top1 = top1_tensor.cpu().numpy()
                    candidate_tokens[start:end, step] = top1
                    matches[start:end, step] = top1 == reference_tokens[start:end, step]
                    surprisals = token_surprisal_nats(logits, target)
                    surprisals_nats[start:end, step] = surprisals.cpu().numpy()
                    if step == reference_tokens.shape[1] - 1:
                        break
                    next_reference = target.reshape(-1, 1)
                    attention_mask = torch.cat(
                        [attention_mask, torch.ones_like(next_reference)],
                        dim=1,
                    )
                    with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                        outputs = model(
                            input_ids=next_reference,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            use_cache=True,
                        )
                    past_key_values = outputs.past_key_values
                    logits = outputs.logits[:, -1, :]
        else:
            for step in range(reference_tokens.shape[1]):
                for start in range(0, prefix.shape[0], batch_size):
                    end = min(start + batch_size, prefix.shape[0])
                    batch_prefix = prefix[start:end]
                    target = torch.tensor(
                        reference_tokens[start:end, step],
                        dtype=torch.long,
                        device="cuda",
                    )
                    with torch.inference_mode(), fp8_forward_context(te, fp8_recipe):
                        logits = model(
                            input_ids=batch_prefix,
                            attention_mask=torch.ones_like(batch_prefix),
                            use_cache=False,
                        ).logits[:, -1, :]
                    top1 = torch.argmax(logits, dim=-1).cpu().numpy()
                    candidate_tokens[start:end, step] = top1
                    matches[start:end, step] = top1 == reference_tokens[start:end, step]
                    surprisals = token_surprisal_nats(logits, target)
                    surprisals_nats[start:end, step] = surprisals.cpu().numpy()
                next_reference = torch.tensor(
                    reference_tokens[:, step],
                    dtype=torch.long,
                    device="cuda",
                ).reshape(-1, 1)
                prefix = torch.cat([prefix, next_reference], dim=1)

        comparison_path = comparison_dir / f"{slug}.npz"
        np.savez_compressed(
            comparison_path,
            contexts=contexts_np,
            reference_tokens=reference_tokens,
            candidate_tokens=candidate_tokens,
            matches=matches,
            surprisals_nats=surprisals_nats,
        )
        write_json(kernel_dir / f"{slug}.json", profile)
        total = int(matches.size)
        matched = int(matches.sum())
        mean_surprisal_nats = float(np.mean(surprisals_nats))
        metadata = {
            "model": model_name,
            "slug": slug,
            "reference_label": reference_label,
            "candidate_label": candidate_label,
            "candidate_gpu_label": gpu_label,
            "precision": precision,
            "codebook_precision": config.get("codebook_precision"),
            "num_samples": int(contexts_np.shape[0]),
            "context_length": int(contexts_np.shape[1]),
            "rollout_steps": int(reference_tokens.shape[1]),
            "batch_size": batch_size,
            "use_kv_cache": use_kv_cache,
            "fp8_format": config.get("fp8_format"),
            "fp8_backend": fp8_backend,
            "fp8_recipe": repr(fp8_recipe) if fp8_recipe is not None else None,
            "linear_modules_replaced": replaced,
            "matches": matched,
            "total": total,
            "agreement": matched / total,
            "agreement_percent": matched * 100.0 / total,
            "mean_surprisal_nats": mean_surprisal_nats,
            "mean_surprisal_bits": nats_to_bits(mean_surprisal_nats),
            "comparison_sha256": sha256_file(comparison_path),
            "kernel_profile_verified": profile["verified"],
            "kernel_profile_marker_events": profile["marker_events"],
        }
        write_json(meta_dir / f"{slug}.json", metadata)
        manifest["models"][model_name] = metadata

        del model, prefix, candidate_tokens, matches, contexts_np, reference_tokens, surprisals_nats
        gc.collect()
        torch.cuda.empty_cache()

    write_json(output_dir / "manifest.json", manifest)
