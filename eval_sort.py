#!/usr/bin/env python3
"""Evaluate a saved sort-task checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from checkpoint import SortCheckpoint
from cli import add_backend_argument, backend_from_args, parser_with_defaults
from device import resolve_device
from sort_data import SortValSet
from sort_eval import SortEvaluator


def parse_args() -> argparse.Namespace:
    parser = parser_with_defaults(
        description="Score a saved checkpoint on the fixed validation set.",
        epilog=(
            "Example:\n"
            "  python eval_sort.py --checkpoint runs/sort/best.pt --backend mps"
        ),
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=Path,
        required=True,
        metavar="PATH",
        help="checkpoint file (.pt) written by train_sort.py",
    )
    parser.add_argument(
        "-V",
        "--val-size",
        type=int,
        default=512,
        metavar="N",
        help="validation set size",
    )
    parser.add_argument(
        "-R",
        "--val-seed",
        type=int,
        default=0,
        help="RNG seed for building the validation set",
    )
    add_backend_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(backend_from_args(args))
    checkpoint = SortCheckpoint.load(args.checkpoint, map_location=device)
    model, task_cfg = checkpoint.load_model(device)
    val = SortValSet.build(task_cfg, args.val_size, args.val_seed)
    metrics = SortEvaluator(model, val, device).evaluate()

    console = Console()
    console.print(f"checkpoint: {args.checkpoint}")
    console.print(f"trained step: {checkpoint.step}")
    if checkpoint.metrics:
        console.print(f"saved metrics: {checkpoint.metrics}")
    exact_label = (
        "—"
        if metrics.exact_match is None
        else f"exact_match={metrics.exact_match:.3f}"
    )
    console.print(
        f"val_loss={metrics.val_loss:.4f}  "
        f"suffix_acc={metrics.suffix_token_acc:.3f}  "
        f"{exact_label}"
    )


if __name__ == "__main__":
    main()
