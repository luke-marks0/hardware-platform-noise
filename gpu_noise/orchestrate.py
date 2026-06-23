from __future__ import annotations

import argparse
import datetime as dt
import os
import shlex
from pathlib import Path
from typing import Any, Iterable

from .constants import REMOTE_ROOT
from .platforms import build_platform_specs
from .remote import (
    remote_bootstrap_command,
    remote_quant_evaluate_command,
    remote_quant_reference_command,
)
from .summary import summarize_rollout_results
from .types import PlatformSpec
from .utils import (
    condition_specs,
    dedupe_conditions,
    eprint,
    is_fp4_precision,
    normalize_model_args,
    normalize_precision_args,
    normalize_precision_name,
    now_stamp,
    slugify,
    write_json,
)
from .vast import (
    VastCli,
    attach_ssh_key,
    create_instance,
    get_ssh_info,
    read_ssh_public_key_arg,
    scp_dir_to_remote,
    scp_to_remote,
    select_offer,
    ssh_command,
    tar_from_remote,
    wait_for_instance,
    wait_for_ssh,
)


def local_script_path() -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / "precision_matrix.py"


def local_package_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "gpu_noise"


def upload_code_to_remote(ssh_info: Any, script_path: Path, *, identity: str | None) -> None:
    scp_to_remote(ssh_info, script_path, f"{REMOTE_ROOT}/", identity=identity)
    scp_dir_to_remote(ssh_info, local_package_dir(), REMOTE_ROOT, identity=identity)


def run_vast_instance_job(
    *,
    args: argparse.Namespace,
    vast: VastCli,
    spec: PlatformSpec,
    platform_label: str,
    stage_label: str,
    script_path: Path,
    config_path: Path,
    commands: list[str],
    downloads: list[tuple[str, Path]],
    upload_dirs: list[tuple[Path, str]] | None = None,
) -> None:
    selected = select_offer(
        vast,
        spec,
        max_dph=args.max_dph,
        exclude_host_ids=set(args.exclude_host_id or []),
    )
    instance_id: int | None = None
    try:
        instance_id = create_instance(
            vast,
            selected,
            image=args.image,
            disk_gb=args.disk_gb,
            label=f"{platform_label}-{stage_label}",
            ssh_public_key=(
                read_ssh_public_key_arg(args.attach_ssh_key)
                if args.attach_ssh_key
                else None
            ),
        )
        if args.attach_ssh_key:
            attach_ssh_key(vast, instance_id, args.attach_ssh_key)
        wait_for_instance(
            vast,
            instance_id,
            timeout_s=args.boot_timeout_s,
            poll_s=args.poll_s,
        )
        ssh_info = get_ssh_info(vast, instance_id)
        wait_for_ssh(
            ssh_info,
            identity=args.identity,
            timeout_s=args.ssh_timeout_s,
            poll_s=args.poll_s,
        )
        ssh_command(
            ssh_info,
            f"mkdir -p {REMOTE_ROOT}",
            identity=args.identity,
        )
        upload_code_to_remote(ssh_info, script_path, identity=args.identity)
        scp_to_remote(
            ssh_info,
            config_path,
            f"{REMOTE_ROOT}/",
            identity=args.identity,
        )
        for local_dir, remote_parent in upload_dirs or []:
            ssh_command(
                ssh_info,
                f"mkdir -p {shlex.quote(remote_parent)}",
                identity=args.identity,
            )
            scp_dir_to_remote(
                ssh_info,
                local_dir,
                remote_parent,
                identity=args.identity,
            )
        ssh_command(
            ssh_info,
            remote_bootstrap_command(
                args.install_transformer_engine,
                args.fp8_backend,
                upgrade_te=not getattr(args, "no_upgrade_transformer_engine", False),
                require_fp4=getattr(args, "require_fp4", False),
            ),
            identity=args.identity,
        )
        for command in commands:
            ssh_command(ssh_info, command, identity=args.identity)
        for remote, local_dir in downloads:
            tar_from_remote(
                ssh_info,
                remote,
                local_dir,
                identity=args.identity,
            )
    finally:
        if instance_id is not None:
            if args.keep_instances:
                eprint(f"Keeping {platform_label} {stage_label} instance {instance_id}.")
            else:
                eprint(f"Destroying {platform_label} {stage_label} instance {instance_id}.")
                vast.run(["destroy", "instance", str(instance_id)], raw=True)


def validate_reference_root(reference_root: Path, labels: list[str], models: list[str]) -> None:
    missing: list[str] = []
    for label in labels:
        for model_name in models:
            expected = reference_root / label / "tokens" / f"{slugify(model_name)}.npz"
            if not expected.exists():
                missing.append(str(expected))
    if missing:
        raise SystemExit(
            "Missing rollout reference token files:\n  " + "\n  ".join(missing)
        )


def orchestrate_quant_score_existing_run(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.vast_api_key_env)
    vast = VastCli(api_key=api_key, dry_run=args.dry_run)
    config = build_quant_matrix_config(args)
    if conditions_use_fp4(config["score_conditions"]):
        validate_fp4_run_shape(config)
        args.install_transformer_engine = True
        args.require_fp4 = True

    reference_condition_labels = [
        condition["label"] for condition in config["reference_conditions"]
    ]
    reference_conditions_by_label = {
        condition["label"]: condition for condition in config["reference_conditions"]
    }
    score_condition_labels = [
        condition["label"] for condition in config["score_conditions"]
    ]
    reference_root = Path(args.reference_root).resolve()
    validate_reference_root(
        reference_root,
        reference_condition_labels,
        config["models"],
    )

    specs_by_label = {
        label: PlatformSpec(
            label=label,
            query=values["query"],
            gpu_name_regex=values["gpu_name_regex"],
            expected_sm=(
                tuple(values["expected_sm"])
                if values.get("expected_sm") is not None
                else None
            ),
        )
        for label, values in config["platform_specs"].items()
    }

    output_dir = Path(args.output_dir or f"runs/quant_score_existing_{now_stamp()}").resolve()
    eval_dir = output_dir / "eval"
    summary_dir = output_dir / "surprisal_matrix"
    output_dir.mkdir(parents=True, exist_ok=True)
    config["reference_root"] = str(reference_root)
    write_json(output_dir / "config.json", config)

    if args.dry_run:
        eprint(f"Dry run config written to {output_dir / 'config.json'}")
        for label in config["gpu_types"]:
            eprint(f"{label} query: {specs_by_label[label].query}")
        eprint("Reference rows: " + ", ".join(reference_condition_labels))
        eprint("Scorer columns: " + ", ".join(score_condition_labels))
        return

    script_path = local_script_path()
    if not script_path.exists():
        raise SystemExit(f"Could not find script path {script_path}")
    config_path = output_dir / "config.json"
    upload_dirs = [
        (reference_root / condition_label_value, f"{REMOTE_ROOT}/rollouts/refs/")
        for condition_label_value in reference_condition_labels
    ]
    for gpu_label in config["gpu_types"]:
        gpu_conditions = conditions_for_gpu(
            config,
            gpu_label,
            key="score_conditions",
        )
        if not gpu_conditions:
            continue
        run_vast_instance_job(
            args=args,
            vast=vast,
            spec=specs_by_label[gpu_label],
            platform_label=gpu_label,
            stage_label="quant-score-existing",
            script_path=script_path,
            config_path=config_path,
            upload_dirs=upload_dirs,
            commands=[
                remote_quant_evaluate_command(
                    gpu_label,
                    candidate_condition["label"],
                    reference_condition_label,
                    codebook_precision=(
                        reference_conditions_by_label[reference_condition_label]["precision"]
                        if candidate_condition["precision"] == "int32"
                        else None
                    ),
                )
                for candidate_condition in gpu_conditions
                for reference_condition_label in reference_condition_labels
            ],
            downloads=[
                (
                    f"{REMOTE_ROOT}/rollouts/eval/{reference_condition_label}_to_{candidate_condition['label']}",
                    eval_dir,
                )
                for candidate_condition in gpu_conditions
                for reference_condition_label in reference_condition_labels
            ],
        )

    summarize_rollout_results(
        eval_dir=eval_dir,
        output_dir=summary_dir,
        platform_order=None,
        reference_order=reference_condition_labels,
        candidate_order=score_condition_labels,
    )
    eprint(f"Wrote existing-reference surprisal matrices under {summary_dir}")


def build_quant_matrix_config(args: argparse.Namespace) -> dict[str, Any]:
    specs = build_platform_specs(
        disk_gb=args.disk_gb,
        platform_query=args.platform_query,
        platform_regex=args.platform_regex,
        platform_sm=args.platform_sm,
    )
    gpu_labels = args.gpu_types or ["H100", "L40S"]
    for label in gpu_labels:
        if label not in specs:
            raise SystemExit(
                f"Unknown GPU type {label!r}. Known labels: {', '.join(sorted(specs))}. "
                "Use --platform-query LABEL=..., --platform-regex LABEL=..., and "
                "--platform-sm LABEL=... for custom GPU types."
            )
        if not specs[label].query:
            raise SystemExit(f"GPU type {label!r} has no Vast query.")
    precisions = normalize_precision_args(args.precisions)
    reference_precisions = (
        normalize_precision_args(args.reference_precisions)
        if getattr(args, "reference_precisions", None)
        else list(precisions)
    )
    score_precisions = (
        normalize_precision_args(args.score_precisions)
        if getattr(args, "score_precisions", None)
        else list(precisions)
    )
    reference_conditions = condition_specs(gpu_labels, reference_precisions)
    score_conditions = condition_specs(gpu_labels, score_precisions)
    conditions = dedupe_conditions([*reference_conditions, *score_conditions])
    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "experiment": "quant-matrix",
        "model_suite": getattr(args, "model_suite", "default"),
        "models": normalize_model_args(
            args.models,
            suite=getattr(args, "model_suite", "default"),
        ),
        "platforms": gpu_labels,
        "gpu_types": gpu_labels,
        "precisions": precisions,
        "reference_precisions": reference_precisions,
        "score_precisions": score_precisions,
        "conditions": conditions,
        "reference_conditions": reference_conditions,
        "score_conditions": score_conditions,
        "platform_specs": {
            label: {
                "query": specs[label].query,
                "gpu_name_regex": specs[label].gpu_name_regex,
                "expected_sm": (
                    list(specs[label].expected_sm)
                    if specs[label].expected_sm is not None
                    else None
                ),
            }
            for label in gpu_labels
        },
        "num_samples": args.num_samples,
        "context_length": args.context_length,
        "batch_size": args.batch_size,
        "warmup_batches": args.warmup_batches,
        "seed": args.seed,
        "rollout_steps": args.rollout_steps,
        "temperature": 1.0,
        "prompt_source": args.prompt_source,
        "prompt_dataset": args.prompt_dataset,
        "prompt_split": args.prompt_split,
        "prompt_count": args.prompt_count,
        "prompt_language": args.prompt_language,
        "prompt_mode": args.prompt_mode,
        "prompt_min_chars": args.prompt_min_chars,
        "prompt_shuffle_buffer": args.prompt_shuffle_buffer,
        "use_kv_cache": args.use_kv_cache,
        "fp8_format": "E4M3",
        "fp8_backend": args.fp8_backend,
        "allow_unverified_tensor_cores": args.allow_unverified_tensor_cores,
    }


def conditions_for_gpu(
    config: dict[str, Any],
    gpu_label: str,
    *,
    key: str = "conditions",
) -> list[dict[str, Any]]:
    return [
        condition
        for condition in config[key]
        if condition["gpu_label"] == gpu_label
    ]


def config_uses_fp4(config: dict[str, Any]) -> bool:
    return conditions_use_fp4(config.get("conditions", []))


def conditions_use_fp4(conditions: Iterable[dict[str, Any]]) -> bool:
    return any(
        is_fp4_precision(normalize_precision_name(str(condition["precision"])))
        for condition in conditions
    )


def validate_fp4_run_shape(config: dict[str, Any]) -> None:
    if not config_uses_fp4(config):
        return
    batch_size = int(config["batch_size"])
    num_samples = int(config["num_samples"])
    context_length = int(config["context_length"])
    if batch_size % 16 != 0:
        raise SystemExit(
            "FP4 Tensor Engine GEMMs require batch_size to be a multiple of 16 "
            "for rollout prefixes. Pass --batch-size 16 or another multiple of 16."
        )
    if num_samples % batch_size != 0:
        raise SystemExit(
            "FP4 rollout scoring requires --num-samples to be a multiple of "
            "--batch-size so the final batch also has tensor-core-compatible dimensions."
        )
    if context_length % 16 != 0:
        raise SystemExit(
            "FP4 profiler warmup requires --context-length to be a multiple of 16."
        )


def orchestrate_quant_matrix_run(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.vast_api_key_env)
    vast = VastCli(api_key=api_key, dry_run=args.dry_run)
    config = build_quant_matrix_config(args)
    validate_fp4_run_shape(config)
    if config_uses_fp4(config):
        args.install_transformer_engine = True
        args.require_fp4 = True
    specs_by_label = {
        label: PlatformSpec(
            label=label,
            query=values["query"],
            gpu_name_regex=values["gpu_name_regex"],
            expected_sm=(
                tuple(values["expected_sm"])
                if values.get("expected_sm") is not None
                else None
            ),
        )
        for label, values in config["platform_specs"].items()
    }

    output_dir = Path(args.output_dir or f"runs/quant_matrix_{now_stamp()}").resolve()
    refs_dir = output_dir / "refs"
    eval_dir = output_dir / "eval"
    summary_dir = output_dir / "surprisal_matrix"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", config)

    reference_condition_labels = [
        condition["label"] for condition in config["reference_conditions"]
    ]
    reference_conditions_by_label = {
        condition["label"]: condition for condition in config["reference_conditions"]
    }
    score_condition_labels = [
        condition["label"] for condition in config["score_conditions"]
    ]
    if args.dry_run:
        eprint(f"Dry run config written to {output_dir / 'config.json'}")
        for label in config["gpu_types"]:
            eprint(f"{label} query: {specs_by_label[label].query}")
        eprint("Reference rows: " + ", ".join(reference_condition_labels))
        eprint("Scorer columns: " + ", ".join(score_condition_labels))
        eprint(
            "Stages: reference collection once per GPU type, then scorer matrix "
            "once per GPU type."
        )
        return

    script_path = local_script_path()
    if not script_path.exists():
        raise SystemExit(f"Could not find script path {script_path}")
    config_path = output_dir / "config.json"

    if len(config["gpu_types"]) == 1:
        gpu_label = config["gpu_types"][0]
        gpu_reference_conditions = conditions_for_gpu(
            config,
            gpu_label,
            key="reference_conditions",
        )
        gpu_score_conditions = conditions_for_gpu(
            config,
            gpu_label,
            key="score_conditions",
        )
        run_vast_instance_job(
            args=args,
            vast=vast,
            spec=specs_by_label[gpu_label],
            platform_label=gpu_label,
            stage_label="quant-reference-and-score",
            script_path=script_path,
            config_path=config_path,
            commands=[
                *[
                    remote_quant_reference_command(gpu_label, condition["label"])
                    for condition in gpu_reference_conditions
                ],
                *[
                    remote_quant_evaluate_command(
                        gpu_label,
                        candidate_condition["label"],
                        reference_condition_label,
                        codebook_precision=(
                            reference_conditions_by_label[reference_condition_label]["precision"]
                            if candidate_condition["precision"] == "int32"
                            else None
                        ),
                    )
                    for candidate_condition in gpu_score_conditions
                    for reference_condition_label in reference_condition_labels
                ],
            ],
            downloads=[
                *[
                    (f"{REMOTE_ROOT}/rollouts/refs/{condition['label']}", refs_dir)
                    for condition in gpu_reference_conditions
                ],
                *[
                    (
                        f"{REMOTE_ROOT}/rollouts/eval/{reference_condition_label}_to_{candidate_condition['label']}",
                        eval_dir,
                    )
                    for candidate_condition in gpu_score_conditions
                    for reference_condition_label in reference_condition_labels
                ],
            ],
        )
        summarize_rollout_results(
            eval_dir=eval_dir,
            output_dir=summary_dir,
            platform_order=None,
            reference_order=reference_condition_labels,
            candidate_order=score_condition_labels,
        )
        eprint(f"Wrote quantization surprisal matrices under {summary_dir}")
        return

    for gpu_label in config["gpu_types"]:
        gpu_conditions = conditions_for_gpu(
            config,
            gpu_label,
            key="reference_conditions",
        )
        if not gpu_conditions:
            continue
        run_vast_instance_job(
            args=args,
            vast=vast,
            spec=specs_by_label[gpu_label],
            platform_label=gpu_label,
            stage_label="quant-reference",
            script_path=script_path,
            config_path=config_path,
            commands=[
                remote_quant_reference_command(gpu_label, condition["label"])
                for condition in gpu_conditions
            ],
            downloads=[
                (f"{REMOTE_ROOT}/rollouts/refs/{condition['label']}", refs_dir)
                for condition in gpu_conditions
            ],
        )

    upload_dirs = [
        (refs_dir / condition_label_value, f"{REMOTE_ROOT}/rollouts/refs/")
        for condition_label_value in reference_condition_labels
    ]
    for gpu_label in config["gpu_types"]:
        gpu_conditions = conditions_for_gpu(
            config,
            gpu_label,
            key="score_conditions",
        )
        if not gpu_conditions:
            continue
        run_vast_instance_job(
            args=args,
            vast=vast,
            spec=specs_by_label[gpu_label],
            platform_label=gpu_label,
            stage_label="quant-score",
            script_path=script_path,
            config_path=config_path,
            upload_dirs=upload_dirs,
            commands=[
                remote_quant_evaluate_command(
                    gpu_label,
                    candidate_condition["label"],
                    reference_condition_label,
                    codebook_precision=(
                        reference_conditions_by_label[reference_condition_label]["precision"]
                        if candidate_condition["precision"] == "int32"
                        else None
                    ),
                )
                for candidate_condition in gpu_conditions
                for reference_condition_label in reference_condition_labels
            ],
            downloads=[
                (
                    f"{REMOTE_ROOT}/rollouts/eval/{reference_condition_label}_to_{candidate_condition['label']}",
                    eval_dir,
                )
                for candidate_condition in gpu_conditions
                for reference_condition_label in reference_condition_labels
            ],
        )

    summarize_rollout_results(
        eval_dir=eval_dir,
        output_dir=summary_dir,
        platform_order=None,
        reference_order=reference_condition_labels,
        candidate_order=score_condition_labels,
    )
    eprint(f"Wrote quantization surprisal matrices under {summary_dir}")
