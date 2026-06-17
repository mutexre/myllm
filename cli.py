"""Shared argparse helpers."""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

from device import ComputeBackend, AMP_CHOICES

BACKEND_CHOICES = [backend.value for backend in ComputeBackend]


class HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    """Show defaults and preserve epilog newlines."""


def parse_backend(value: str) -> ComputeBackend:
    return ComputeBackend(value)


def add_backend_argument(
    parser: argparse.ArgumentParser,
    *,
    default: str = "auto",
) -> None:
    parser.add_argument(
        "-B",
        "--backend",
        metavar="BACKEND",
        choices=BACKEND_CHOICES,
        default=default,
        help=(
            "compute device: auto picks cuda, else mps, else cpu; "
            "use mps on Apple Silicon, cuda on NVIDIA"
        ),
    )


def parser_with_defaults(description: str, epilog: str = "") -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description=description,
        formatter_class=HelpFormatter,
        epilog=epilog,
    )


def backend_from_args(args: argparse.Namespace) -> ComputeBackend:
    return parse_backend(args.backend)


def add_plain_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plain",
        action="store_true",
        help=(
            "plain one-line logs without Rich progress or markup "
            "(recommended for docker logs / SSH)"
        ),
    )


def add_timing_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--timing",
        action="store_true",
        help=(
            "record wall time for batch prep, train, compile warmup, eval, and "
            "checkpoint; print summary at end and a one-line update after each eval"
        ),
    )


def add_amp_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--amp",
        choices=AMP_CHOICES,
        default="off",
        help=(
            "mixed-precision training: bf16 on CUDA (recommended on Ampere+), "
            "fp16 on CUDA/MPS, off for fp32"
        ),
    )


def add_profile_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("profiler")
    group.add_argument(
        "--profile",
        action="store_true",
        help="profile training; writes traces under --logdir/profile unless --profile-dir is set",
    )
    group.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="torch.profiler trace output directory (implies --profile when set alone)",
    )
    group.add_argument(
        "--profile-wait",
        type=int,
        default=1,
        metavar="N",
        help="profiler schedule: skip the first N steps before warmup",
    )
    group.add_argument(
        "--profile-warmup",
        type=int,
        default=1,
        metavar="N",
        help="profiler schedule: warmup steps (not exported as active trace)",
    )
    group.add_argument(
        "--profile-active",
        type=int,
        default=10,
        metavar="N",
        help="profiler schedule: record this many steps per repeat cycle",
    )
    group.add_argument(
        "--profile-repeat",
        type=int,
        default=1,
        metavar="N",
        help="profiler schedule: number of wait/warmup/active cycles",
    )
    group.add_argument(
        "--profile-memory",
        action="store_true",
        help="record CUDA/CPU memory events in the trace (slower)",
    )
    group.add_argument(
        "--profile-stack",
        action="store_true",
        help="record Python call stacks in the trace (slower)",
    )


def make_console(*, plain: bool) -> Console:
    return Console(
        file=sys.stdout,
        no_color=plain,
        force_terminal=not plain,
        markup=not plain,
        highlight=not plain,
    )


def emit(
    console: Console,
    *,
    plain: bool,
    text: str,
    rich: str | None = None,
) -> None:
    if plain:
        print(text, flush=True)
    else:
        console.print(rich if rich is not None else text)


@contextmanager
def train_progress(
    console: Console,
    *,
    plain: bool,
    total: int,
) -> Iterator[Callable[[], None]]:
    if plain:
        yield lambda: None
        return

    with Progress(
        TextColumn("[bold blue]train"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} steps"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("train", total=total)
        yield lambda: progress.update(task, advance=1)
