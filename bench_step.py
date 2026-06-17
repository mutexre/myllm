#!/usr/bin/env python3
"""Micro-benchmark for sort training step throughput (baseline vs torch.compile)."""

from __future__ import annotations

import argparse
import time

import torch
from rich.console import Console
from torch.optim import AdamW

from checkpoint import ModelConfig
from cli import add_amp_argument, add_backend_argument, backend_from_args, parser_with_defaults
from device import (
    COMPILE_MODES,
    make_grad_scaler,
    maybe_compile_model,
    resolve_amp_dtype,
    resolve_device,
    sync_device,
)
from sort_data import SortTaskConfig


def bench_training_steps(
    *,
    model: torch.nn.Module,
    cfg: SortTaskConfig,
    device: torch.device,
    batch_size: int,
    lr: float,
    train_seed: int,
    warmup: int,
    steps: int,
    pad_to_task_max: bool,
    amp: str = "off",
) -> float:
    model.to(device)
    model.train()
    amp_dtype = resolve_amp_dtype(device, amp)
    scaler = make_grad_scaler(device, amp_dtype)
    device_type = device.type
    optimizer = AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(train_seed)

    for _ in range(warmup):
        batch, step_mask = cfg.sample_train_batch(
            batch_size,
            device,
            generator,
            pad_to_task_max=pad_to_task_max,
        )
        model.training_step(
            batch,
            optimizer,
            loss_mask=step_mask,
            amp_dtype=amp_dtype,
            scaler=scaler,
            device_type=device_type,
        )

    sync_device(device)
    start = time.perf_counter()
    for _ in range(steps):
        batch, step_mask = cfg.sample_train_batch(
            batch_size,
            device,
            generator,
            pad_to_task_max=pad_to_task_max,
        )
        model.training_step(
            batch,
            optimizer,
            loss_mask=step_mask,
            amp_dtype=amp_dtype,
            scaler=scaler,
            device_type=device_type,
        )
    sync_device(device)
    elapsed = time.perf_counter() - start
    return steps / elapsed


def parse_args() -> argparse.Namespace:
    parser = parser_with_defaults(
        description="Benchmark sort training step throughput (baseline vs torch.compile).",
        epilog=(
            "Examples:\n"
            "  python bench_step.py --backend mps --batch-size 512 --max-len 16\n"
            "  python bench_step.py --min-len 16 --max-len 16 --compile-mode reduce-overhead\n"
            "  python bench_step.py --baseline-only --warmup 30 --steps 200"
        ),
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=64,
        metavar="N",
        help="training batch size",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=1,
        metavar="N",
        help="minimum integers per training example (inclusive)",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=8,
        metavar="N",
        help="maximum integers per training example (inclusive)",
    )
    parser.add_argument(
        "-m",
        "--max-value",
        type=int,
        default=10,
        metavar="N",
        help="sample integers from [0, N)",
    )
    parser.add_argument(
        "-l",
        "--lr",
        type=float,
        default=3e-4,
        help="AdamW learning rate",
    )
    parser.add_argument(
        "-T",
        "--train-seed",
        type=int,
        default=1,
        help="RNG seed for online training batches",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        metavar="N",
        help="warmup steps before timing (covers torch.compile)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        metavar="N",
        help="timed training steps after warmup",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="benchmark only the uncompiled model",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="benchmark only the torch.compile model",
    )
    model = parser.add_argument_group("model architecture")
    model.add_argument("--embed-size", type=int, default=64, metavar="N")
    model.add_argument("--hidden-size", type=int, default=128, metavar="N")
    model.add_argument("--num-layers", type=int, default=2, metavar="N")
    model.add_argument("--num-heads", type=int, default=4, metavar="N")
    model.add_argument("--dropout", type=float, default=0.1)
    model.add_argument("--max-seq-len", type=int, default=None, metavar="N")
    model.add_argument(
        "--compile-mode",
        choices=COMPILE_MODES,
        default=None,
        help="torch.compile mode for the compiled run (default: default)",
    )
    model.add_argument(
        "--no-pad-to-max",
        action="store_true",
        help="do not pad batches to task_seq_len (default pads when min_len != max_len)",
    )
    add_backend_argument(parser)
    add_amp_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.baseline_only and args.compile_only:
        raise SystemExit("use at most one of --baseline-only and --compile-only")
    if args.min_len > args.max_len:
        raise SystemExit(f"min_len ({args.min_len}) must be <= max_len ({args.max_len})")
    if args.warmup < 0:
        raise SystemExit(f"warmup must be >= 0, got {args.warmup}")
    if args.steps < 1:
        raise SystemExit(f"steps must be >= 1, got {args.steps}")
    if args.embed_size % args.num_heads != 0:
        raise SystemExit(
            f"embed_size ({args.embed_size}) must be divisible by num_heads ({args.num_heads})"
        )

    cfg = SortTaskConfig(
        min_len=args.min_len,
        max_len=args.max_len,
        max_value=args.max_value,
    )
    model_config = ModelConfig(
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
    )
    device = resolve_device(backend_from_args(args))
    resolve_amp_dtype(device, args.amp)
    console = Console()
    pad_to_task_max = cfg.min_len != cfg.max_len and not args.no_pad_to_max

    run_baseline = not args.compile_only
    run_compiled = not args.baseline_only
    compile_mode = args.compile_mode or "default"

    console.print(
        f"device={device}  amp={args.amp}  batch={args.batch_size}  "
        f"len=[{cfg.min_len},{cfg.max_len}]  "
        f"max_value={cfg.max_value}  task_seq_len={cfg.seq_len}  "
        f"pad_to_task_max={pad_to_task_max}  "
        f"warmup={args.warmup}  timed_steps={args.steps}"
    )

    results: dict[str, float] = {}

    if run_baseline:
        console.print("[bold]baseline[/bold] (no torch.compile)")
        baseline_model = model_config.build(cfg)
        results["baseline"] = bench_training_steps(
            model=baseline_model,
            cfg=cfg,
            device=device,
            batch_size=args.batch_size,
            lr=args.lr,
            train_seed=args.train_seed,
            warmup=args.warmup,
            steps=args.steps,
            pad_to_task_max=pad_to_task_max,
            amp=args.amp,
        )
        console.print(f"  {results['baseline']:.2f} steps/s")

    if run_compiled:
        console.print(f"[bold]compiled[/bold] (torch.compile mode={compile_mode})")
        compiled_model = model_config.build(cfg)
        compiled_model = maybe_compile_model(
            compiled_model,
            enabled=True,
            mode=compile_mode,
            device=device,
        )
        results["compiled"] = bench_training_steps(
            model=compiled_model,
            cfg=cfg,
            device=device,
            batch_size=args.batch_size,
            lr=args.lr,
            train_seed=args.train_seed,
            warmup=args.warmup,
            steps=args.steps,
            pad_to_task_max=pad_to_task_max,
            amp=args.amp,
        )
        console.print(f"  {results['compiled']:.2f} steps/s")

    if "baseline" in results and "compiled" in results:
        speedup = results["compiled"] / results["baseline"]
        console.print(
            f"[cyan]speedup[/cyan] {speedup:.2f}x  "
            f"({results['compiled'] - results['baseline']:+.2f} steps/s)"
        )


if __name__ == "__main__":
    main()
