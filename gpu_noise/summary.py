from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

from .utils import import_numpy, read_json, write_json


def discover_rollout_eval_dirs(eval_dir: Path) -> list[Path]:
    dirs = [
        path
        for path in eval_dir.iterdir()
        if path.is_dir() and (path / "comparisons").is_dir()
    ]
    if not dirs:
        raise SystemExit(f"No corrected-rollout comparison directories found under {eval_dir}.")
    return sorted(dirs)


def parse_rollout_direction(name: str) -> tuple[str, str]:
    if "_to_" not in name:
        raise ValueError(f"Could not parse rollout direction directory name {name!r}.")
    reference, candidate = name.split("_to_", 1)
    if not reference or not candidate:
        raise ValueError(f"Could not parse rollout direction directory name {name!r}.")
    return reference, candidate


def summarize_rollout_results(
    *,
    eval_dir: Path,
    output_dir: Path,
    platform_order: list[str] | None,
    reference_order: list[str] | None = None,
    candidate_order: list[str] | None = None,
) -> dict[str, Any]:
    np = import_numpy()
    eval_dirs = discover_rollout_eval_dirs(eval_dir)
    directions = {
        path.name: (*parse_rollout_direction(path.name), path)
        for path in eval_dirs
    }
    if reference_order is not None or candidate_order is not None:
        row_labels = reference_order or sorted(
            {str(values[0]) for values in directions.values()}
        )
        col_labels = candidate_order or sorted(
            {str(values[1]) for values in directions.values()}
        )
    else:
        labels = platform_order or sorted(
            {label for values in directions.values() for label in values[:2]}
        )
        row_labels = labels
        col_labels = labels
    output_dir.mkdir(parents=True, exist_ok=True)

    common_slugs: set[str] | None = None
    for path in eval_dirs:
        slugs = {item.stem for item in (path / "comparisons").glob("*.npz")}
        common_slugs = slugs if common_slugs is None else common_slugs & slugs
    if not common_slugs:
        raise SystemExit(f"No common corrected-rollout comparisons found under {eval_dir}.")

    result: dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_dir": str(eval_dir),
        "direction": (
            "matrix[row][column] uses row GPU's teacher-forced reference tokens; "
            "top1 agreement checks column GPU argmax, surprisal is "
            "-log p_column(row_token | row-forced prefix)"
        ),
        "platforms": row_labels if row_labels == col_labels else sorted(set(row_labels) | set(col_labels)),
        "reference_labels": row_labels,
        "candidate_labels": col_labels,
        "models": {},
    }

    for slug in sorted(common_slugs):
        top1_matrix = [
            [1.0 if row_label == col_label else None for col_label in col_labels]
            for row_label in row_labels
        ]
        surprisal_matrix_nats = [
            [None for _ in col_labels]
            for _ in row_labels
        ]
        direction_summaries: dict[str, Any] = {}
        model_name = slug
        for direction_name, (reference, candidate, path) in directions.items():
            comparison_path = path / "comparisons" / f"{slug}.npz"
            metadata_path = path / "metadata" / f"{slug}.json"
            comparison = np.load(comparison_path)
            matches = comparison["matches"].astype(np.bool_, copy=False)
            total = int(matches.size)
            matched = int(matches.sum())
            agreement = matched / total
            per_step = np.mean(matches, axis=0)
            surprisals_nats = (
                comparison["surprisals_nats"].astype(np.float64, copy=False)
                if "surprisals_nats" in comparison.files
                else None
            )
            metadata = read_json(metadata_path) if metadata_path.exists() else {}
            model_name = str(metadata.get("model", model_name))
            summary = {
                "reference_label": reference,
                "candidate_label": candidate,
                "matches": matched,
                "total": total,
                "agreement": agreement,
                "agreement_percent": agreement * 100.0,
                "per_step_agreement": per_step.tolist(),
                "per_step_agreement_percent": (per_step * 100.0).tolist(),
            }
            if surprisals_nats is not None:
                mean_surprisal_nats = float(np.mean(surprisals_nats))
                per_step_surprisal_nats = np.mean(surprisals_nats, axis=0)
                summary.update(
                    {
                        "mean_surprisal_nats": mean_surprisal_nats,
                        "mean_surprisal_bits": mean_surprisal_nats / math.log(2.0),
                        "per_step_surprisal_nats": per_step_surprisal_nats.tolist(),
                        "per_step_surprisal_bits": (
                            per_step_surprisal_nats / math.log(2.0)
                        ).tolist(),
                    }
                )
            direction_summaries[direction_name] = summary
            if reference in row_labels and candidate in col_labels:
                row = row_labels.index(reference)
                col = col_labels.index(candidate)
                top1_matrix[row][col] = agreement
                if surprisals_nats is not None:
                    surprisal_matrix_nats[row][col] = float(np.mean(surprisals_nats))

        filled_top1_matrix: list[list[float]] = []
        for row in top1_matrix:
            filled_row = []
            for value in row:
                if value is None:
                    filled_row.append(float("nan"))
                else:
                    filled_row.append(float(value))
            filled_top1_matrix.append(filled_row)

        filled_surprisal_matrix_nats: list[list[float]] = []
        for row in surprisal_matrix_nats:
            filled_row = []
            for value in row:
                if value is None:
                    filled_row.append(float("nan"))
                else:
                    filled_row.append(float(value))
            filled_surprisal_matrix_nats.append(filled_row)
        filled_surprisal_matrix_bits = [
            [value / math.log(2.0) for value in row]
            for row in filled_surprisal_matrix_nats
        ]

        surprisal_delta_nats: list[list[float]] = []
        for row_index, row in enumerate(filled_surprisal_matrix_nats):
            row_label = row_labels[row_index]
            baseline = (
                row[col_labels.index(row_label)]
                if row_label in col_labels
                else float("nan")
            )
            surprisal_delta_nats.append([value - baseline for value in row])
        surprisal_delta_bits = [
            [value / math.log(2.0) for value in row]
            for row in surprisal_delta_nats
        ]

        result["models"][model_name] = {
            "slug": slug,
            "platforms": row_labels if row_labels == col_labels else sorted(set(row_labels) | set(col_labels)),
            "reference_labels": row_labels,
            "candidate_labels": col_labels,
            "corrected_top1_agreement_matrix": filled_top1_matrix,
            "corrected_top1_agreement_percent_matrix": [
                [value * 100.0 for value in row] for row in filled_top1_matrix
            ],
            "teacher_forced_surprisal_nats_matrix": filled_surprisal_matrix_nats,
            "teacher_forced_surprisal_bits_matrix": filled_surprisal_matrix_bits,
            "teacher_forced_surprisal_delta_nats_matrix": surprisal_delta_nats,
            "teacher_forced_surprisal_delta_bits_matrix": surprisal_delta_bits,
            "directions": direction_summaries,
        }

        csv_path = output_dir / f"{slug}_corrected_top1_agreement.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["reference_row_candidate_col", *col_labels])
            for label, row in zip(row_labels, filled_top1_matrix, strict=True):
                writer.writerow([label, *row])

        surprisal_csv_path = output_dir / f"{slug}_teacher_forced_surprisal_bits.csv"
        with surprisal_csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["reference_row_candidate_col", *col_labels])
            for label, row in zip(row_labels, filled_surprisal_matrix_bits, strict=True):
                writer.writerow([label, *row])

        surprisal_delta_csv_path = output_dir / f"{slug}_teacher_forced_surprisal_delta_bits.csv"
        with surprisal_delta_csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["reference_row_candidate_col", *col_labels])
            for label, row in zip(row_labels, surprisal_delta_bits, strict=True):
                writer.writerow([label, *row])

        per_step_path = output_dir / f"{slug}_corrected_top1_per_step.csv"
        max_steps = max(
            len(summary["per_step_agreement"])
            for summary in direction_summaries.values()
        )
        with per_step_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["step", *sorted(direction_summaries)])
            for step in range(max_steps):
                row = [step + 1]
                for direction_name in sorted(direction_summaries):
                    values = direction_summaries[direction_name]["per_step_agreement"]
                    row.append(values[step] if step < len(values) else "")
                writer.writerow(row)

        surprisal_per_step = {
            direction_name: summary["per_step_surprisal_bits"]
            for direction_name, summary in direction_summaries.items()
            if "per_step_surprisal_bits" in summary
        }
        if surprisal_per_step:
            surprisal_per_step_path = output_dir / f"{slug}_teacher_forced_surprisal_per_step_bits.csv"
            max_surprisal_steps = max(len(values) for values in surprisal_per_step.values())
            with surprisal_per_step_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["step", *sorted(surprisal_per_step)])
                for step in range(max_surprisal_steps):
                    row = [step + 1]
                    for direction_name in sorted(surprisal_per_step):
                        values = surprisal_per_step[direction_name]
                        row.append(values[step] if step < len(values) else "")
                    writer.writerow(row)

    write_json(output_dir / "corrected_rollout_top1.json", result)
    return result


def summarize_rollout_command(args: argparse.Namespace) -> None:
    result = summarize_rollout_results(
        eval_dir=Path(args.eval_dir),
        output_dir=Path(args.output_dir),
        platform_order=args.platform_order,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
