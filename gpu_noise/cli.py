from __future__ import annotations

import argparse

from .constants import DEFAULT_IMAGE, MODEL_SUITES, SUPPORTED_PRECISIONS
from .orchestrate import orchestrate_quant_matrix_run, orchestrate_quant_score_existing_run
from .rollout import collect_rollout_reference, evaluate_rollout_reference
from .summary import summarize_rollout_command


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-suite",
        choices=sorted(MODEL_SUITES),
        default="default",
        help="Built-in model suite to use when --models is omitted.",
    )
    parser.add_argument("--models", nargs="*", help="Model IDs, space or comma separated.")


def add_matrix_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gpu-types",
        nargs="*",
        default=["H100", "L40S"],
        help="GPU labels to test. Built-ins include H100, H200, L40S, A100, RTX4090, RTX6000Ada, BLACKWELL.",
    )
    parser.add_argument(
        "--precisions",
        nargs="*",
        default=["bf16", "fp16", "fp8-e4m3"],
        help=(
            "Precision modes used for both teachers and scorers unless "
            "--reference-precisions or --score-precisions is provided. "
            f"Supported: {', '.join(SUPPORTED_PRECISIONS)}."
        ),
    )
    parser.add_argument("--reference-precisions", nargs="*", help="Teacher/reference precision modes.")
    parser.add_argument("--score-precisions", nargs="*", help="Scorer/candidate precision modes.")
    parser.add_argument("--platform-query", action="append", help="Override/add as LABEL=query.")
    parser.add_argument("--platform-regex", action="append", help="Override/add GPU-name regex as LABEL=regex.")
    parser.add_argument("--platform-sm", action="append", help="Override/add expected SM as LABEL=MAJOR.MINOR or LABEL=none.")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--prompt-source",
        choices=["builtin", "wildchat"],
        default="builtin",
        help="Prompt corpus used to build context windows.",
    )
    parser.add_argument("--prompt-dataset", default="allenai/WildChat")
    parser.add_argument("--prompt-split", default="train")
    parser.add_argument("--prompt-count", type=int, default=512)
    parser.add_argument("--prompt-language", default="English")
    parser.add_argument(
        "--prompt-mode",
        choices=["first-user", "conversation"],
        default="first-user",
        help="Use the first user prompt or the full conversation text for WildChat.",
    )
    parser.add_argument("--prompt-min-chars", type=int, default=24)
    parser.add_argument("--prompt-shuffle-buffer", type=int, default=10000)
    parser.add_argument(
        "--use-kv-cache",
        action="store_true",
        help="Score rollout tokens one at a time with model KV cache.",
    )


def add_vast_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--disk-gb", type=int, default=120)
    parser.add_argument("--max-dph", type=float, help="Reject offers above this $/hr price.")
    parser.add_argument(
        "--exclude-host-id",
        type=int,
        action="append",
        help="Skip a Vast host id. Can be passed more than once.",
    )
    parser.add_argument("--boot-timeout-s", type=int, default=3600)
    parser.add_argument("--ssh-timeout-s", type=int, default=900)
    parser.add_argument("--poll-s", type=int, default=20)
    parser.add_argument("--vast-api-key-env", default="VAST_API_KEY")
    parser.add_argument("--identity", help="SSH private key path, if Vast should not use the default.")
    parser.add_argument("--attach-ssh-key", help="SSH public key text or path to attach after creation.")
    parser.add_argument("--install-transformer-engine", action="store_true")
    parser.add_argument(
        "--no-upgrade-transformer-engine",
        action="store_true",
        help="Use the Transformer Engine bundled in the image instead of pip-upgrading it.",
    )
    parser.add_argument(
        "--fp8-backend",
        choices=["torch-scaled-mm", "transformer-engine"],
        default="torch-scaled-mm",
        help="Backend used for FP8 precision modes.",
    )
    parser.add_argument("--allow-unverified-tensor-cores", action="store_true")
    parser.add_argument("--keep-instances", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure teacher-forced top1 agreement and surprisal across GPU/precision conditions."
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{matrix,score-existing,summarize}",
    )

    matrix = subparsers.add_parser(
        "matrix",
        aliases=["quant-matrix"],
        help="Rent Vast instances and build top1/surprisal matrices.",
    )
    add_model_args(matrix)
    add_matrix_args(matrix)
    add_vast_args(matrix)
    matrix.set_defaults(func=orchestrate_quant_matrix_run)

    score_existing = subparsers.add_parser(
        "score-existing",
        aliases=["quant-score-existing"],
        help="Score existing reference tokens and build top1/surprisal matrices.",
    )
    score_existing.add_argument("--reference-root", required=True)
    add_model_args(score_existing)
    add_matrix_args(score_existing)
    add_vast_args(score_existing)
    score_existing.set_defaults(func=orchestrate_quant_score_existing_run)

    reference = subparsers.add_parser("rollout-reference", help=argparse.SUPPRESS)
    reference.add_argument("--config", required=True)
    reference.add_argument("--gpu-label", required=True)
    reference.add_argument("--condition-label")
    reference.add_argument("--output-dir", required=True)
    reference.set_defaults(func=collect_rollout_reference)

    score = subparsers.add_parser("rollout-evaluate", help=argparse.SUPPRESS)
    score.add_argument("--config", required=True)
    score.add_argument("--gpu-label", required=True)
    score.add_argument("--condition-label")
    score.add_argument("--reference-label", required=True)
    score.add_argument("--reference-dir", required=True)
    score.add_argument(
        "--codebook-precision",
        help="Precision whose codebook should be used when the candidate condition is int32.",
    )
    score.add_argument("--output-dir", required=True)
    score.set_defaults(func=evaluate_rollout_reference)

    summarize = subparsers.add_parser("summarize", help="Summarize downloaded eval directories.")
    summarize.add_argument("--eval-dir", required=True)
    summarize.add_argument("--output-dir", required=True)
    summarize.add_argument("--platform-order", nargs="*")
    summarize.set_defaults(func=summarize_rollout_command)

    subparsers._choices_actions = [
        action
        for action in subparsers._choices_actions
        if action.dest not in {"rollout-reference", "rollout-evaluate"}
    ]

    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    args.func(args)
