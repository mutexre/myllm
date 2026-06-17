"""Wall-clock stage timing for training (optional via --timing)."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from rich.console import Console

from cli import emit
from device import sync_device


@dataclass
class StageStats:
    total_sec: float = 0.0
    count: int = 0

    def add(self, dt: float) -> None:
        self.total_sec += dt
        self.count += 1

    @property
    def avg_ms(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total_sec / self.count * 1000.0


class StageTimer:
    """Accumulates wall time per stage; GPU stages optionally synchronize."""

    def __init__(self, *, enabled: bool, device: torch.device) -> None:
        self.enabled = enabled
        self.device = device
        self.stages: dict[str, StageStats] = {}
        self.train_step_times: list[float] = []
        self._run_start = time.perf_counter()

    def _stats(self, name: str) -> StageStats:
        if name not in self.stages:
            self.stages[name] = StageStats()
        return self.stages[name]

    @contextmanager
    def stage(self, name: str, *, sync: bool = False) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        if sync:
            sync_device(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            if sync:
                sync_device(self.device)
            self._stats(name).add(time.perf_counter() - start)

    @contextmanager
    def train_step(self) -> Iterator[None]:
        """Time one optimizer step; records per-step duration for compile split."""
        if not self.enabled:
            yield
            return
        sync_device(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            sync_device(self.device)
            self.train_step_times.append(time.perf_counter() - start)

    def compile_train_split(self, *, compile_enabled: bool) -> tuple[float, int, float, int]:
        """Split train-step time into compile warmup vs steady-state train."""
        times = self.train_step_times
        if not times:
            return 0.0, 0, 0.0, 0
        if not compile_enabled:
            total = sum(times)
            return 0.0, 0, total, len(times)

        if len(times) < 4:
            return sum(times), len(times), 0.0, 0

        tail = times[len(times) // 5 :]
        sorted_tail = sorted(tail)
        baseline = sorted_tail[len(sorted_tail) // 4]
        threshold = max(baseline * 2.5, 1e-6)

        compile_sec = 0.0
        compile_n = 0
        train_sec = 0.0
        train_n = 0
        for dt in times:
            if dt > threshold:
                compile_sec += dt
                compile_n += 1
            else:
                train_sec += dt
                train_n += 1
        return compile_sec, compile_n, train_sec, train_n

    def total_wall_sec(self) -> float:
        return time.perf_counter() - self._run_start

    def _rows(self, *, compile_enabled: bool) -> list[tuple[str, float, int, float, str]]:
        compile_sec, compile_n, train_sec, train_n = self.compile_train_split(
            compile_enabled=compile_enabled
        )
        rows: list[tuple[str, float, int, float, str]] = []

        batch = self.stages.get("batch")
        if batch and batch.count:
            rows.append(("batch", batch.total_sec, batch.count, batch.avg_ms, ""))

        if compile_n:
            avg = compile_sec / compile_n * 1000.0
            rows.append(("compile", compile_sec, compile_n, avg, "torch.compile warmup"))

        if train_n:
            avg = train_sec / train_n * 1000.0
            rows.append(("train", train_sec, train_n, avg, ""))

        for name in ("eval", "checkpoint"):
            stats = self.stages.get(name)
            if stats and stats.count:
                rows.append((name, stats.total_sec, stats.count, stats.avg_ms, ""))

        accounted = sum(r[1] for r in rows)
        other = max(self.total_wall_sec() - accounted, 0.0)
        if other >= 0.05:
            rows.append(("other", other, 0, 0.0, "logging, I/O, gaps"))
        return rows

    def format_summary(self, *, compile_enabled: bool, compact: bool = False) -> str:
        if not self.enabled:
            return ""

        wall = self.total_wall_sec()
        rows = self._rows(compile_enabled=compile_enabled)

        if compact:
            parts = []
            for name, sec, _, _, _ in rows:
                if name == "other":
                    continue
                pct = (sec / wall * 100.0) if wall > 0 else 0.0
                parts.append(f"{name} {pct:.0f}%")
            _, _, train_sec, train_n = self.compile_train_split(
                compile_enabled=compile_enabled
            )
            throughput = (train_n / train_sec) if train_sec > 0 else 0.0
            return (
                f"timing ({wall:.1f}s): "
                f"{', '.join(parts)}"
                f" | train {throughput:.1f} steps/s"
            )

        lines = [f"timing ({wall:.1f}s wall):"]
        for name, sec, count, avg_ms, note in rows:
            pct = (sec / wall * 100.0) if wall > 0 else 0.0
            if count:
                suffix = f"  avg {avg_ms:7.1f}ms  n={count}"
            else:
                suffix = ""
            extra = f"  ({note})" if note else ""
            lines.append(f"  {name:12s}{sec:7.1f}s {pct:5.1f}%{suffix}{extra}")

        _, _, train_sec, train_n = self.compile_train_split(compile_enabled=compile_enabled)
        if train_n and train_sec > 0:
            lines.append(f"  train throughput: {train_n / train_sec:.1f} steps/s (steady train stage)")
        return "\n".join(lines)

    def report(
        self,
        console: Console,
        *,
        plain: bool,
        compile_enabled: bool,
        compact: bool = False,
    ) -> None:
        text = self.format_summary(compile_enabled=compile_enabled, compact=compact)
        if not text:
            return
        emit(console, plain=plain, text=text, rich=f"[dim]{text}[/dim]")
