#!/usr/bin/env python3
"""Entrypoint for GPU precision top1/surprisal experiments."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu_noise.cli import main


if __name__ == "__main__":
    main()
