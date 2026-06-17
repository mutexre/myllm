"""Optional torch.profiler integration for training (--profile / --profile-dir)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Iterator

import torch
from rich.console import Console

from cli import emit


class TrainProfiler:
    """Profiles a window of training steps with separate data vs train labels."""

    def __init__(
        self,
        profile_dir: Path | None,
        *,
        device: torch.device,
        console: Console,
        plain: bool = False,
        wait: int = 1,
        warmup: int = 1,
        active: int = 10,
        repeat: int = 1,
        record_memory: bool = False,
        with_stack: bool = False,
    ) -> None:
        self.profile_dir = profile_dir
        self.enabled = profile_dir is not None
        self.device = device
        self.console = console
        self.plain = plain
        self.wait = wait
        self.warmup = warmup
        self.active = active
        self.repeat = repeat
        self.record_memory = record_memory
        self.with_stack = with_stack
        self._prof: torch.profiler.profile | None = None

    @property
    def cycle_steps(self) -> int:
        return self.repeat * (self.wait + self.warmup + self.active)

    def __enter__(self) -> TrainProfiler:
        if not self.enabled:
            return self
        assert self.profile_dir is not None
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        emit(
            self.console,
            plain=self.plain,
            text=(
                f"profiler: wait={self.wait} warmup={self.warmup} "
                f"active={self.active} repeat={self.repeat} "
                f"({self.cycle_steps} steps) -> {self.profile_dir}"
            ),
        )

        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        self._prof = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=self.wait,
                warmup=self.warmup,
                active=self.active,
                repeat=self.repeat,
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                self.profile_dir.as_posix()
            ),
            record_shapes=True,
            profile_memory=self.record_memory,
            with_stack=self.with_stack,
        )
        self._prof.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if not self.enabled or self._prof is None:
            return

        self._prof.__exit__(exc_type, exc_val, exc_tb)
        assert self.profile_dir is not None

        sort_key = "cuda_time_total" if self.device.type == "cuda" else "cpu_time_total"
        table = self._prof.key_averages().table(
            sort_by=sort_key,
            row_limit=30,
        )
        summary_path = self.profile_dir / "key_averages.txt"
        summary_path.write_text(table + "\n", encoding="utf-8")

        emit(
            self.console,
            plain=self.plain,
            text=f"profile traces: {self.profile_dir}",
        )
        emit(
            self.console,
            plain=self.plain,
            text=(
                f"  view: tensorboard --logdir {self.profile_dir.as_posix()} "
                "(Profile tab) or chrome://tracing with exported JSON"
            ),
        )
        emit(self.console, plain=self.plain, text=f"  summary: {summary_path}")
        emit(self.console, plain=self.plain, text=table)

    def step(self) -> None:
        if self._prof is not None:
            self._prof.step()

    @contextmanager
    def record(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        with torch.profiler.record_function(name):
            yield


def resolve_profile_dir(
    *,
    enabled: bool,
    profile_dir: Path | None,
    logdir: Path,
) -> Path | None:
    if not enabled and profile_dir is None:
        return None
    return profile_dir or (logdir / "profile")
