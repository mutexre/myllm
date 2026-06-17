"""
Sort integers as a text LM task.

Presentation:
    52 8 131 | 8 52 131

Encoding is **character-level**, not number-level:
    131  ->  '1' '3' '1'   (three digit tokens, not one "131" token)
    52   ->  '5' '2'

We never zero-pad numbers (no "007") and never add one vocab entry per integer.
Raising max_value to allow 2- or 3-digit numbers only makes sequences longer;
vocab size stays 13.

Training samples array length uniformly from [min_len, max_len] each step.
Batches are padded to the longest sequence in that batch.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import IntEnum
from multiprocessing import get_context
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from multiprocessing.context import BaseContext


class SortChar(IntEnum):
    """
    Fixed 13-token char vocabulary.

    Named members are structural tokens only. Decimal digits '0'..'9' occupy
    ids 1..10 — use from_digit() / from_char(), not D0..D9 enum entries.
    """

    PAD = 0
    SPACE = 11
    SEP = 12

    _DIGIT_LO = 1  # id for character '0'
    _DIGIT_HI = 10  # id for character '9'

    @classmethod
    def _missing_(cls, value: object) -> SortChar:
        """Allow ids 1..10 as digit tokens without listing D0..D9."""
        if isinstance(value, int) and cls._DIGIT_LO <= value <= cls._DIGIT_HI:
            member = int.__new__(cls, value)
            member._name_ = f"D{value - cls._DIGIT_LO}"
            member._value_ = value
            return member
        raise ValueError(f"{value!r} is not a valid {cls.__name__}")

    @property
    def char(self) -> str:
        if self is SortChar.PAD:
            return "<pad>"
        if self is SortChar.SPACE:
            return " "
        if self is SortChar.SEP:
            return "|"
        if self._DIGIT_LO <= int(self) <= self._DIGIT_HI:
            return str(int(self) - self._DIGIT_LO)
        raise ValueError(f"invalid SortChar id: {int(self)}")

    @classmethod
    def from_digit(cls, digit: int) -> SortChar:
        """Map integer 0..9 to its single-character token."""
        if not 0 <= digit <= 9:
            raise ValueError(f"digit must be 0..9, got {digit}")
        return cls(cls._DIGIT_LO + digit)

    @classmethod
    def from_char(cls, ch: str) -> SortChar:
        if ch == "<pad>":
            return cls.PAD
        if ch == " ":
            return cls.SPACE
        if ch == "|":
            return cls.SEP
        if len(ch) == 1 and ch.isdigit():
            return cls.from_digit(int(ch))
        raise ValueError(f"unsupported character: {ch!r}")

    @classmethod
    def all_chars(cls) -> frozenset[str]:
        return frozenset({"<pad>", " ", "|", *"0123456789"})

    @classmethod
    def vocab_size(cls) -> int:
        """Always 13 until we add new structural chars (not per-number tokens)."""
        return len(cls.all_chars())

    @classmethod
    def encode(cls, text: str) -> list[int]:
        unknown = set(text) - cls.all_chars()
        if unknown:
            raise ValueError(f"unsupported characters: {sorted(unknown)}")
        return [cls.from_char(ch) for ch in text]

    @classmethod
    def decode(cls, tokens: list[int] | torch.Tensor) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return "".join(cls(token).char for token in tokens if token != SortChar.PAD)


@dataclass(frozen=True)
class SortTaskConfig:
    """Task bounds: variable array length and value range."""

    min_len: int = 1
    max_len: int = 8
    max_value: int = 10  # sample integers in [0, max_value)
    sep: str = SortChar.SEP.char

    def __post_init__(self) -> None:
        if self.sep != SortChar.SEP.char:
            raise ValueError(f"only '{SortChar.SEP.char}' separator is supported, got {self.sep!r}")
        if self.min_len < 1:
            raise ValueError(f"min_len must be >= 1, got {self.min_len}")
        if self.max_len < self.min_len:
            raise ValueError(f"max_len must be >= min_len, got {self.max_len} < {self.min_len}")

    @classmethod
    def from_stored(cls, data: dict) -> SortTaskConfig:
        """Load config from checkpoint, including legacy array_len-only payloads."""
        if "min_len" in data and "max_len" in data:
            return cls(
                min_len=data["min_len"],
                max_len=data["max_len"],
                max_value=data.get("max_value", 10),
                sep=data.get("sep", SortChar.SEP.char),
            )
        array_len = data.get("array_len", 8)
        return cls(
            min_len=array_len,
            max_len=array_len,
            max_value=data.get("max_value", 10),
            sep=data.get("sep", SortChar.SEP.char),
        )

    @property
    def vocab_size(self) -> int:
        return SortChar.vocab_size()

    @property
    def max_digits_per_number(self) -> int:
        if self.max_value <= 1:
            return 1
        return len(str(self.max_value - 1))

    def side_token_len_for(self, array_len: int) -> int:
        """Token length of one number list with the given count of integers."""
        return array_len * self.max_digits_per_number + max(array_len - 1, 0)

    def suffix_token_len_for(self, array_len: int) -> int:
        """
        Greedy-decode steps after format_prompt.

        Includes the space after '|' plus the sorted number list — one more token
        than side_token_len_for().
        """
        return self.side_token_len_for(array_len) + 1

    def seq_len_for(self, array_len: int) -> int:
        """Worst-case token length for one example with array_len integers."""
        sep_tokens = len(f" {self.sep} ")
        side = self.side_token_len_for(array_len)
        return side + sep_tokens + side

    @property
    def seq_len(self) -> int:
        """Worst-case token length at max_len (used for model budget)."""
        return self.seq_len_for(self.max_len)

    def format_sequence(
        self,
        unsorted: list[int] | torch.Tensor,
        sorted_vals: list[int] | torch.Tensor,
    ) -> str:
        """Full training string: prompt + sorted suffix."""
        if isinstance(unsorted, torch.Tensor):
            unsorted = unsorted.tolist()
        if isinstance(sorted_vals, torch.Tensor):
            sorted_vals = sorted_vals.tolist()
        left = " ".join(str(x) for x in unsorted)
        right = " ".join(str(x) for x in sorted_vals)
        return f"{left} {self.sep} {right}"

    def format_prompt(self, unsorted: list[int] | torch.Tensor) -> str:
        """Prefix through separator (used for greedy eval generation)."""
        if isinstance(unsorted, torch.Tensor):
            unsorted = unsorted.tolist()
        left = " ".join(str(x) for x in unsorted)
        return f"{left} {self.sep}"

    def sample_train_batch(
        self,
        batch_size: int,
        device: torch.device | str,
        generator: torch.Generator,
        *,
        pad_to_task_max: bool = False,
        worker_pool: BatchWorkerPool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Online random batch; each row gets its own sampled array length."""
        rows: list[tuple[list[int], list[int]]] = []
        for _ in range(batch_size):
            length = int(
                torch.randint(self.min_len, self.max_len + 1, (1,), generator=generator)
            )
            unsorted = torch.randint(
                0,
                self.max_value,
                (length,),
                generator=generator,
            ).tolist()
            sorted_vals = sorted(unsorted)
            rows.append((unsorted, sorted_vals))
        pad_to = self.seq_len if pad_to_task_max else None
        if worker_pool is not None:
            batch = worker_pool.encode_rows(rows, pad_to=pad_to)
        else:
            batch = SortBatch.from_rows(rows, self, pad_to=pad_to)
        return batch.to(device)


@dataclass(frozen=True)
class SortExample:
    """One padded token sequence and next-token loss mask."""

    tokens: tuple[int, ...]
    loss_mask: tuple[bool, ...]

    @classmethod
    def from_arrays(
        cls,
        unsorted: torch.Tensor | list[int],
        sorted_vals: torch.Tensor | list[int],
        cfg: SortTaskConfig,
    ) -> SortExample:
        if isinstance(unsorted, torch.Tensor):
            array_len = unsorted.numel()
        else:
            array_len = len(unsorted)
        text = cfg.format_sequence(unsorted, sorted_vals)
        tokens = SortChar.encode(text)
        budget = cfg.seq_len_for(array_len)
        if len(tokens) > budget:
            raise ValueError(
                f"encoded length {len(tokens)} exceeds budget {budget} for array_len={array_len}"
            )
        mask = cls._loss_mask(tokens)
        pad_count = budget - len(tokens)
        if pad_count:
            tokens = [*tokens, *[SortChar.PAD] * pad_count]
            mask = [*mask, *[False] * pad_count]
        return cls(tokens=tuple(tokens), loss_mask=tuple(mask))

    @staticmethod
    def _loss_mask(tokens: list[int]) -> list[bool]:
        """
        Causal LM targets: predict sorted suffix after '|'.

        Mask[i] is True when target token[i+1] is part of the sorted answer
        (not prompt, not trailing pad).
        """
        sep_idx = tokens.index(SortChar.SEP)
        return [
            i >= sep_idx and tokens[i + 1] != SortChar.PAD
            for i in range(len(tokens) - 1)
        ]


@dataclass
class SortBatch:
    """Stacked batch of SortExample rows, padded to a common length."""

    tokens: torch.Tensor
    loss_mask: torch.Tensor

    @classmethod
    def from_rows(
        cls,
        rows: list[tuple[list[int], list[int]]],
        cfg: SortTaskConfig,
        *,
        pad_to: int | None = None,
    ) -> SortBatch:
        examples = [SortExample.from_arrays(u, s, cfg) for u, s in rows]
        return cls.stack(examples, pad_to=pad_to)

    @classmethod
    def stack(
        cls,
        examples: list[SortExample],
        *,
        pad_to: int | None = None,
    ) -> SortBatch:
        batch_len = max(len(example.tokens) for example in examples)
        if pad_to is not None:
            if pad_to < batch_len:
                raise ValueError(f"pad_to {pad_to} is smaller than longest row {batch_len}")
            batch_len = pad_to
        token_rows: list[list[int]] = []
        mask_rows: list[list[bool]] = []
        for example in examples:
            pad = batch_len - len(example.tokens)
            token_rows.append([*example.tokens, *[SortChar.PAD] * pad])
            mask_rows.append([*example.loss_mask, *[False] * pad])
        return cls(
            tokens=torch.tensor(token_rows, dtype=torch.long),
            loss_mask=torch.tensor(mask_rows, dtype=torch.bool),
        )

    def to(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tokens.to(device), self.loss_mask.to(device)


_worker_cfg: SortTaskConfig | None = None


def _init_batch_worker(cfg: SortTaskConfig) -> None:
    global _worker_cfg
    _worker_cfg = cfg


def _encode_row(row: tuple[list[int], list[int]]) -> SortExample:
    if _worker_cfg is None:
        raise RuntimeError("batch worker pool was not initialized with SortTaskConfig")
    unsorted, sorted_vals = row
    return SortExample.from_arrays(unsorted, sorted_vals, _worker_cfg)


def resolve_batch_workers(workers: int) -> int:
    """Map CLI value to a worker count (0=off, -1=auto capped at 8)."""
    if workers == 0:
        return 0
    if workers < 0:
        cpus = os.cpu_count() or 1
        return max(1, min(cpus - 1, 8))
    return workers


class BatchWorkerPool:
    """Process pool that parallelizes SortExample encoding across CPU cores."""

    _MIN_ROWS_PER_WORKER = 4

    def __init__(self, workers: int, cfg: SortTaskConfig) -> None:
        self.workers = workers
        self.cfg = cfg
        self._executor: ProcessPoolExecutor | None = None
        if workers > 0:
            ctx: BaseContext = get_context("spawn")
            self._executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_batch_worker,
                initargs=(cfg,),
            )

    def encode_rows(
        self,
        rows: list[tuple[list[int], list[int]]],
        *,
        pad_to: int | None = None,
    ) -> SortBatch:
        if self._executor is None or len(rows) < self.workers * self._MIN_ROWS_PER_WORKER:
            return SortBatch.from_rows(rows, self.cfg, pad_to=pad_to)
        chunksize = max(1, len(rows) // (self.workers * 4))
        examples = list(self._executor.map(_encode_row, rows, chunksize=chunksize))
        return SortBatch.stack(examples, pad_to=pad_to)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self) -> BatchWorkerPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


@dataclass
class SortValSet:
    """Fixed offline validation set with variable-length rows."""

    tokens: torch.Tensor
    loss_mask: torch.Tensor
    unsorted: tuple[tuple[int, ...], ...]
    sorted_vals: tuple[tuple[int, ...], ...]
    cfg: SortTaskConfig

    def __len__(self) -> int:
        return len(self.unsorted)

    @classmethod
    def build(
        cls,
        cfg: SortTaskConfig,
        size: int,
        seed: int,
        *,
        pad_to_task_max: bool = False,
    ) -> SortValSet:
        generator = torch.Generator().manual_seed(seed)
        rows: list[tuple[list[int], list[int]]] = []
        for _ in range(size):
            length = int(
                torch.randint(cfg.min_len, cfg.max_len + 1, (1,), generator=generator)
            )
            unsorted = torch.randint(
                0,
                cfg.max_value,
                (length,),
                generator=generator,
            ).tolist()
            rows.append((unsorted, sorted(unsorted)))

        pad_to = cfg.seq_len if pad_to_task_max else None
        batch = SortBatch.from_rows(rows, cfg, pad_to=pad_to)
        return cls(
            tokens=batch.tokens,
            loss_mask=batch.loss_mask,
            unsorted=tuple(tuple(row[0]) for row in rows),
            sorted_vals=tuple(tuple(row[1]) for row in rows),
            cfg=cfg,
        )
