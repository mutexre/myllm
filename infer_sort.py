#!/usr/bin/env python3
"""Run greedy sort inference on random sequences."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from rich.console import Console
from rich.table import Table

from checkpoint import SortCheckpoint
from cli import add_backend_argument, backend_from_args, parser_with_defaults
from device import resolve_device
from sort_data import SortTaskConfig
from sort_eval import greedy_generate_suffix, parse_int_list


@dataclass(frozen=True)
class InferenceRange:
    min_len: int
    max_len: int
    min_value: int
    max_value: int

    def __post_init__(self) -> None:
        if self.min_len < 1:
            raise ValueError(f"min_len must be >= 1, got {self.min_len}")
        if self.max_len < self.min_len:
            raise ValueError(
                f"max_len must be >= min_len, got {self.max_len} < {self.min_len}"
            )
        if self.min_value > self.max_value:
            raise ValueError(
                f"min_value must be <= max_value, got {self.min_value} > {self.max_value}"
            )

    @property
    def max_value_exclusive(self) -> int:
        """Upper bound for SortTaskConfig digit budgeting (values are inclusive)."""
        return self.max_value + 1


@dataclass(frozen=True)
class InferenceCase:
    unsorted: tuple[int, ...]
    expected: tuple[int, ...]


def _task_config_for_case(unsorted: list[int], value_hi_exclusive: int) -> SortTaskConfig:
    length = len(unsorted)
    return SortTaskConfig(
        min_len=length,
        max_len=length,
        max_value=value_hi_exclusive,
    )


def sample_cases(
    count: int,
    bounds: InferenceRange,
    seed: int,
) -> list[InferenceCase]:
    generator = torch.Generator().manual_seed(seed)
    cases: list[InferenceCase] = []
    for _ in range(count):
        length = int(
            torch.randint(bounds.min_len, bounds.max_len + 1, (1,), generator=generator)
        )
        unsorted = torch.randint(
            bounds.min_value,
            bounds.max_value + 1,
            (length,),
            generator=generator,
        ).tolist()
        cases.append(InferenceCase(tuple(unsorted), tuple(sorted(unsorted))))
    return cases


@dataclass(frozen=True)
class InferenceResult:
    case: InferenceCase
    predicted: tuple[int, ...]
    suffix: str
    skipped: bool = False
    skip_reason: str = ""

    @property
    def correct(self) -> bool:
        return not self.skipped and self.predicted == self.case.expected


class SortInferenceRunner:
    def __init__(
        self,
        model,
        *,
        device: torch.device | str,
        value_hi_exclusive: int,
        max_seq_len: int,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.value_hi_exclusive = value_hi_exclusive
        self.max_seq_len = max_seq_len

    @torch.inference_mode()
    def run_case(self, case: InferenceCase) -> InferenceResult:
        cfg = _task_config_for_case(list(case.unsorted), self.value_hi_exclusive)
        if cfg.seq_len > self.max_seq_len:
            return InferenceResult(
                case=case,
                predicted=(),
                suffix="",
                skipped=True,
                skip_reason=(
                    f"seq_len {cfg.seq_len} exceeds model max_seq_len {self.max_seq_len}"
                ),
            )

        prompt = cfg.format_prompt(list(case.unsorted))
        suffix = greedy_generate_suffix(
            self.model,
            prompt,
            suffix_token_budget=cfg.suffix_token_len_for(len(case.unsorted)),
            device=self.device,
        )
        predicted = tuple(parse_int_list(suffix))
        return InferenceResult(case=case, predicted=predicted, suffix=suffix)

    @torch.inference_mode()
    def run_cases(self, cases: list[InferenceCase]) -> list[InferenceResult]:
        return [self.run_case(case) for case in cases]


def parse_args() -> argparse.Namespace:
    parser = parser_with_defaults(
        description="Greedy decode on randomly sampled sort examples.",
        epilog=(
            "Example:\n"
            "  python infer_sort.py --checkpoint runs/sort/best.pt \\\n"
            "    --count 20 --min-len 4 --max-len 12 --min-value 0 --max-value 99 --backend mps"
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
        "-N",
        "--count",
        type=int,
        default=10,
        metavar="N",
        help="how many random sequences to generate and decode",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=8,
        metavar="N",
        help="minimum number of integers per sequence (inclusive)",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=8,
        metavar="N",
        help="maximum number of integers per sequence (inclusive)",
    )
    parser.add_argument(
        "--min-value",
        type=int,
        default=0,
        metavar="N",
        help="minimum integer value in each sequence (inclusive)",
    )
    parser.add_argument(
        "--max-value",
        type=int,
        default=9,
        metavar="N",
        help="maximum integer value in each sequence (inclusive)",
    )
    parser.add_argument(
        "-S",
        "--seed",
        type=int,
        default=0,
        help="RNG seed for sampling test sequences",
    )
    add_backend_argument(parser)
    parser.add_argument(
        "-f",
        "--failures-only",
        action="store_true",
        help="print only incorrect or skipped cases",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="print summary table only, hide per-example output",
    )
    return parser.parse_args()


def _print_case(console: Console, result: InferenceResult, index: int) -> None:
    unsorted = " ".join(str(x) for x in result.case.unsorted)
    expected = " ".join(str(x) for x in result.case.expected)
    if result.skipped:
        console.print(f"[yellow]#{index} SKIP[/yellow] {unsorted}  ({result.skip_reason})")
        return
    predicted = " ".join(str(x) for x in result.predicted)
    tag = "[green]OK[/green]" if result.correct else "[red]FAIL[/red]"
    console.print(f"{tag} #{index}  in: {unsorted} |")
    console.print(f"       expect: {expected}")
    console.print(f"       got:    {predicted or '(empty)'}")


def main() -> None:
    args = parse_args()
    bounds = InferenceRange(
        min_len=args.min_len,
        max_len=args.max_len,
        min_value=args.min_value,
        max_value=args.max_value,
    )
    device = resolve_device(backend_from_args(args))
    checkpoint = SortCheckpoint.load(args.checkpoint, map_location=device)
    model, _ = checkpoint.load_model(device)
    cases = sample_cases(args.count, bounds, args.seed)
    runner = SortInferenceRunner(
        model,
        device=device,
        value_hi_exclusive=bounds.max_value_exclusive,
        max_seq_len=model.max_seq_len,
    )
    results = runner.run_cases(cases)

    console = Console()
    console.print(f"checkpoint: {args.checkpoint}")
    console.print(
        f"count={args.count} len=[{bounds.min_len},{bounds.max_len}] "
        f"values=[{bounds.min_value},{bounds.max_value}] seed={args.seed} "
        f"device={device}"
    )

    if not args.quiet:
        for i, result in enumerate(results, start=1):
            if args.failures_only and result.correct:
                continue
            _print_case(console, result, i)

    evaluated = [r for r in results if not r.skipped]
    correct = sum(1 for r in evaluated if r.correct)
    skipped = sum(1 for r in results if r.skipped)

    table = Table(title="summary")
    table.add_column("metric")
    table.add_column("value")
    table.add_row("total", str(len(results)))
    table.add_row("evaluated", str(len(evaluated)))
    table.add_row("skipped", str(skipped))
    table.add_row("correct", str(correct))
    table.add_row(
        "exact_match",
        f"{(correct / len(evaluated)):.3f}" if evaluated else "n/a",
    )
    console.print(table)


if __name__ == "__main__":
    main()
