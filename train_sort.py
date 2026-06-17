#!/usr/bin/env python3
"""Phase A training for sort-by-LM (task code lives here, not in lm.py)."""

from __future__ import annotations

import argparse
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
from rich.console import Console
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter

from checkpoint import MAX_SEQ_LEN_SLACK, ModelConfig, SortCheckpoint, auto_max_seq_len, model_state_dict
from cli import (
    add_amp_argument,
    add_backend_argument,
    add_plain_argument,
    add_profile_arguments,
    add_timing_argument,
    backend_from_args,
    emit,
    make_console,
    parser_with_defaults,
    train_progress,
)
from device import (
    COMPILE_MODES,
    ComputeBackend,
    available_backends,
    eager_module,
    make_grad_scaler,
    maybe_compile_model,
    resolve_amp_dtype,
    resolve_device,
)
from lm import LM
from profiler import TrainProfiler, resolve_profile_dir
from sort_data import (
    SortTaskConfig,
    SortValSet,
    build_train_dataloader,
    resolve_batch_workers,
)
from sort_eval import SortEvaluator, SortMetrics
from timing import StageTimer


@dataclass
class TrainHistory:
    steps: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    suffix_token_acc: list[float] = field(default_factory=list)
    exact_match: list[float] = field(default_factory=list)

    def append(self, step: int, train_loss: float, metrics: SortMetrics) -> None:
        self.steps.append(step)
        self.train_loss.append(train_loss)
        self.val_loss.append(metrics.val_loss)
        self.suffix_token_acc.append(metrics.suffix_token_acc)
        self.exact_match.append(
            metrics.exact_match if metrics.exact_match is not None else float("nan")
        )


class TrainingLogger:
    """TensorBoard scalars + terminal output."""

    def __init__(self, logdir: Path | None, console: Console, *, plain: bool) -> None:
        self.console = console
        self.plain = plain
        self.writer = SummaryWriter(logdir.as_posix()) if logdir is not None else None
        if logdir is not None:
            emit(
                console,
                plain=plain,
                text=f"TensorBoard: tensorboard --logdir {logdir.parent.as_posix()}",
                rich=f"[dim]TensorBoard:[/dim] tensorboard --logdir {logdir.parent.as_posix()}",
            )

    def log_eval(self, step: int, train_loss: float, metrics: SortMetrics) -> None:
        if self.writer is not None:
            self.writer.add_scalar("loss/train", train_loss, step)
            self.writer.add_scalar("loss/val", metrics.val_loss, step)
            self.writer.add_scalar("acc/suffix_token", metrics.suffix_token_acc, step)
            if metrics.exact_match is not None:
                self.writer.add_scalar("acc/exact_match", metrics.exact_match, step)

        exact_label = "—" if metrics.exact_match is None else f"{metrics.exact_match:.3f}"
        line = (
            f"step {step}  train {train_loss:.4f}  val {metrics.val_loss:.4f}  "
            f"suffix {metrics.suffix_token_acc:.3f}  exact {exact_label}"
        )
        emit(
            self.console,
            plain=self.plain,
            text=line,
            rich=(
                f"step {step}  "
                f"[cyan]train[/cyan] {train_loss:.4f}  "
                f"[magenta]val[/magenta] {metrics.val_loss:.4f}  "
                f"suffix {metrics.suffix_token_acc:.3f}  "
                f"exact {exact_label}"
            ),
        )

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


class SortTrainer:
    def __init__(
        self,
        model: LM,
        cfg: SortTaskConfig,
        *,
        steps: int = 500,
        batch_size: int = 64,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        train_seed: int = 1,
        val_size: int = 512,
        val_seed: int = 0,
        eval_every: int = 25,
        exact_match_every: int = 0,
        checkpoint_every: int = 100,
        device: torch.device | None = None,
        logdir: Path | None = Path("runs/sort"),
        model_config: ModelConfig | None = None,
        pad_to_task_max: bool = False,
        plain: bool = False,
        timing: bool = False,
        compile_enabled: bool = False,
        amp: str = "off",
        profile_dir: Path | None = None,
        profile_wait: int = 1,
        profile_warmup: int = 1,
        profile_active: int = 10,
        profile_repeat: int = 1,
        profile_memory: bool = False,
        profile_stack: bool = False,
        batch_workers: int = 0,
        prefetch_batches: int = 2,
    ) -> None:
        if model.vocab_size < cfg.vocab_size:
            raise ValueError(
                f"model vocab_size {model.vocab_size} < sort vocab_size {cfg.vocab_size}"
            )
        if cfg.seq_len > model.max_seq_len:
            raise ValueError(
                f"sort seq_len {cfg.seq_len} exceeds model max_seq_len {model.max_seq_len}"
            )

        self.model = model
        self.cfg = cfg
        self.steps = steps
        self.batch_size = batch_size
        self.eval_every = eval_every
        self.exact_match_every = exact_match_every
        self.checkpoint_every = checkpoint_every
        self.device = device or resolve_device(ComputeBackend.AUTO)
        self.amp_dtype = resolve_amp_dtype(self.device, amp)
        self.scaler = make_grad_scaler(self.device, self.amp_dtype)
        self.device_type = self.device.type
        self.amp = amp
        self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.train_seed = train_seed
        self.val_set = SortValSet.build(
            cfg,
            val_size,
            val_seed,
            pad_to_task_max=pad_to_task_max,
        )
        self.evaluator = SortEvaluator(eager_module(model), self.val_set, self.device)
        self.plain = plain
        self.console = make_console(plain=plain)
        self.logger = TrainingLogger(logdir, self.console, plain=plain)
        self.run_dir = logdir or Path("runs/sort")
        self.model_config = model_config or ModelConfig()
        self.pad_to_task_max = pad_to_task_max
        self.timing = timing
        self.compile_enabled = compile_enabled
        self.timer = StageTimer(enabled=timing, device=self.device)
        self.profiler = TrainProfiler(
            profile_dir,
            device=self.device,
            console=self.console,
            plain=plain,
            wait=profile_wait,
            warmup=profile_warmup,
            active=profile_active,
            repeat=profile_repeat,
            record_memory=profile_memory,
            with_stack=profile_stack,
        )
        workers = resolve_batch_workers(batch_workers)
        self.batch_workers = workers
        self.prefetch_batches = prefetch_batches
        self._best_val_loss = float("inf")
        self._best_suffix_acc = -1.0
        self._best_exact_match = -1.0

        self.model.to(self.device)

    def _transfer_batch(
        self,
        tokens: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        non_blocking = self.batch_workers > 0 and self.device.type == "cuda"
        return (
            tokens.to(self.device, non_blocking=non_blocking),
            loss_mask.to(self.device, non_blocking=non_blocking),
        )

    def _should_run_exact_match(self, step: int) -> bool:
        if self.exact_match_every <= 0:
            return True
        return step == self.steps or step % self.exact_match_every == 0

    def _is_better_checkpoint(self, metrics: SortMetrics) -> bool:
        if metrics.val_loss < self._best_val_loss - 1e-9:
            return True
        if abs(metrics.val_loss - self._best_val_loss) <= 1e-9:
            if metrics.suffix_token_acc > self._best_suffix_acc + 1e-9:
                return True
            if (
                metrics.exact_match is not None
                and abs(metrics.suffix_token_acc - self._best_suffix_acc) <= 1e-9
                and metrics.exact_match > self._best_exact_match + 1e-9
            ):
                return True
        return False

    def _note_best(self, metrics: SortMetrics) -> None:
        self._best_val_loss = metrics.val_loss
        self._best_suffix_acc = metrics.suffix_token_acc
        if metrics.exact_match is not None:
            self._best_exact_match = metrics.exact_match

    def _save_checkpoint(
        self,
        path: Path,
        step: int,
        metrics: SortMetrics,
    ) -> None:
        with self.timer.stage("checkpoint"):
            saved_metrics: dict[str, float] = {
                "val_loss": metrics.val_loss,
                "suffix_token_acc": metrics.suffix_token_acc,
            }
            if metrics.exact_match is not None:
                saved_metrics["exact_match"] = metrics.exact_match
            SortCheckpoint(
                step=step,
                model_state=model_state_dict(self.model),
                model_config=self.model_config,
                task_config=self.cfg,
                metrics=saved_metrics,
            ).save(path)
        emit(
            self.console,
            plain=self.plain,
            text=f"saved {path}",
            rich=f"[green]saved[/green] {path}",
        )

    def run(self) -> TrainHistory:
        history = TrainHistory()
        final_path = self.run_dir / "checkpoint.pt"
        best_path = self.run_dir / "best.pt"
        last_metrics: SortMetrics | None = None
        last_step = 0
        stop_requested = False

        def request_stop(signum: int, _frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True
            emit(
                self.console,
                plain=self.plain,
                text=f"stop requested (signal {signum}); finishing current step...",
                rich=(
                    f"[yellow]stop requested[/yellow] (signal {signum}); "
                    "finishing current step..."
                ),
            )

        previous_sigint = signal.getsignal(signal.SIGINT)
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)

        pin_memory = self.device.type == "cuda"
        dataloader = build_train_dataloader(
            self.cfg,
            batch_size=self.batch_size,
            train_seed=self.train_seed,
            pad_to_task_max=self.pad_to_task_max,
            num_workers=self.batch_workers,
            prefetch_batches=self.prefetch_batches,
            pin_memory=pin_memory,
        )
        batch_iter = iter(dataloader)

        try:
            with self.profiler:
                with train_progress(
                    self.console, plain=self.plain, total=self.steps
                ) as advance:
                    for step in range(1, self.steps + 1):
                        if stop_requested:
                            break
                        with self.profiler.record("data/batch"):
                            with self.timer.stage("batch"):
                                tokens, step_mask = next(batch_iter)
                                batch, step_mask = self._transfer_batch(tokens, step_mask)
                        with self.profiler.record("train/step"):
                            with self.timer.train_step():
                                loss = self.model.training_step(
                                    batch,
                                    self.optimizer,
                                    loss_mask=step_mask,
                                    amp_dtype=self.amp_dtype,
                                    scaler=self.scaler,
                                    device_type=self.device_type,
                                )
                        last_step = step
                        advance()

                        metrics: SortMetrics | None = None
                        if step == 1 or step % self.eval_every == 0 or step == self.steps:
                            train_loss = float(loss)
                            with self.profiler.record("eval"):
                                with self.timer.stage("eval", sync=True):
                                    metrics = self.evaluator.evaluate(
                                        include_exact_match=self._should_run_exact_match(step)
                                    )
                            last_metrics = metrics
                            history.append(step, train_loss, metrics)
                            self.logger.log_eval(step, train_loss, metrics)
                            if self.timing:
                                self.timer.report(
                                    self.console,
                                    plain=self.plain,
                                    compile_enabled=self.compile_enabled,
                                    compact=True,
                                )
                            if self._is_better_checkpoint(metrics):
                                self._note_best(metrics)
                                self._save_checkpoint(best_path, step, metrics)

                        if self.checkpoint_every > 0 and step % self.checkpoint_every == 0:
                            if metrics is None:
                                with self.profiler.record("eval"):
                                    with self.timer.stage("eval", sync=True):
                                        ckpt_metrics = self.evaluator.evaluate(
                                            include_exact_match=self._should_run_exact_match(step)
                                        )
                            else:
                                ckpt_metrics = metrics
                            self._save_checkpoint(final_path, step, ckpt_metrics)

                        self.profiler.step()
        except KeyboardInterrupt:
            stop_requested = True
            emit(
                self.console,
                plain=self.plain,
                text="interrupted; saving checkpoint...",
                rich="[yellow]interrupted[/yellow]; saving checkpoint...",
            )
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
            signal.signal(signal.SIGTERM, previous_sigterm)
            del batch_iter
            del dataloader

        if stop_requested and last_step > 0:
            ckpt_metrics = last_metrics or self.evaluator.evaluate()
            self._save_checkpoint(final_path, last_step, ckpt_metrics)
        elif last_metrics is not None and (
            self.checkpoint_every == 0 or self.steps % self.checkpoint_every != 0
        ):
            self._save_checkpoint(final_path, self.steps, last_metrics)
        if self.timing:
            self.timer.report(
                self.console,
                plain=self.plain,
                compile_enabled=self.compile_enabled,
                compact=False,
            )
        self.logger.close()
        return history


def parse_args() -> argparse.Namespace:
    parser = parser_with_defaults(
        description="Train a character-level LM to sort integer lists (phase A).",
        epilog=(
            "Examples:\n"
            "  python train_sort.py --backend mps\n"
            "  python train_sort.py --steps 1000 --batch-size 128 --eval-every 10\n\n"
            "Writes runs/sort/checkpoint.pt every --checkpoint-every steps and runs/sort/best.pt (best val loss).\n"
            "View metrics:\n"
            "  tensorboard --logdir runs"
        ),
    )
    parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=500,
        metavar="N",
        help="number of optimizer steps",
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
        "--batch-workers",
        type=int,
        default=0,
        metavar="N",
        help=(
            "DataLoader worker processes that prefetch CPU batches (0=sync in main thread, "
            "-1=auto up to 8)"
        ),
    )
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=2,
        metavar="N",
        help=(
            "batches buffered per worker in DataLoader's prefetch queue "
            "(ring capacity = N × --batch-workers when workers > 0)"
        ),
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
        help="sample integers from [0, N); use 10 for single-digit values",
    )
    parser.add_argument(
        "-l",
        "--lr",
        type=float,
        default=3e-4,
        help="AdamW learning rate",
    )
    parser.add_argument(
        "-V",
        "--val-size",
        type=int,
        default=512,
        metavar="N",
        help="fixed validation set size (val_seed controls sampling)",
    )
    parser.add_argument(
        "-T",
        "--train-seed",
        type=int,
        default=1,
        help="RNG seed for online training batches",
    )
    parser.add_argument(
        "-R",
        "--val-seed",
        type=int,
        default=0,
        help="RNG seed for building the fixed validation set",
    )
    parser.add_argument(
        "-e",
        "--eval-every",
        type=int,
        default=25,
        metavar="N",
        help="run validation and log metrics every N steps",
    )
    parser.add_argument(
        "--exact-match-every",
        type=int,
        default=0,
        metavar="N",
        help=(
            "run greedy exact_match eval every N steps (0 = on every eval); "
            "val loss and suffix acc still run every --eval-every"
        ),
    )
    parser.add_argument(
        "-C",
        "--checkpoint-every",
        type=int,
        default=100,
        metavar="N",
        help="save runs/sort/checkpoint.pt every N steps (0 = only at end)",
    )
    parser.add_argument(
        "-d",
        "--logdir",
        type=Path,
        default=Path("runs/sort"),
        help="TensorBoard log dir and checkpoint directory",
    )
    parser.add_argument(
        "-q",
        "--no-tensorboard",
        action="store_true",
        help="disable TensorBoard scalar logging (checkpoints still saved)",
    )
    model = parser.add_argument_group("model architecture")
    model.add_argument(
        "--embed-size",
        type=int,
        default=64,
        metavar="N",
        help="token/position embedding dimension",
    )
    model.add_argument(
        "--hidden-size",
        type=int,
        default=128,
        metavar="N",
        help="transformer FFN hidden dimension",
    )
    model.add_argument(
        "--num-layers",
        type=int,
        default=2,
        metavar="N",
        help="number of transformer blocks",
    )
    model.add_argument(
        "--num-heads",
        type=int,
        default=4,
        metavar="N",
        help="attention heads (embed_size must be divisible by this)",
    )
    model.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="dropout probability",
    )
    model.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        metavar="N",
        help=(
            "positional embedding budget; default max(128, task worst-case seq_len + 8) "
            "from --max-len and --max-value"
        ),
    )
    model.add_argument(
        "--compile",
        action="store_true",
        help="wrap the model with torch.compile (first steps are slower while compiling)",
    )
    model.add_argument(
        "--compile-mode",
        choices=COMPILE_MODES,
        default=None,
        help="torch.compile mode (default: default; avoid max-autotune on MPS)",
    )
    model.add_argument(
        "--no-pad-to-max",
        action="store_true",
        help=(
            "do not pad training batches to task worst-case seq_len; by default variable "
            "len=[min_len,max_len] pads every batch to task_seq_len for stable shapes"
        ),
    )
    add_backend_argument(parser)
    add_plain_argument(parser)
    add_timing_argument(parser)
    add_amp_argument(parser)
    add_profile_arguments(parser)
    return parser.parse_args()


def resolve_pad_to_task_max(args: argparse.Namespace, cfg: SortTaskConfig) -> bool:
    if args.no_pad_to_max:
        return False
    return cfg.min_len != cfg.max_len


def warn_compile_settings(
    console: Console,
    cfg: SortTaskConfig,
    *,
    plain: bool,
    compile_enabled: bool,
    pad_to_task_max: bool,
) -> None:
    if not compile_enabled or pad_to_task_max or cfg.min_len == cfg.max_len:
        return
    text = (
        f"warning: --compile with variable len=[{cfg.min_len},{cfg.max_len}] and "
        "--no-pad-to-max changes sequence length every batch; torch._dynamo will "
        "recompile and training will be very slow."
    )
    emit(console, plain=plain, text=text, rich=f"[yellow]{text}[/yellow]")


def warn_max_seq_len_budget(
    console: Console,
    cfg: SortTaskConfig,
    model_max_seq_len: int,
    *,
    plain: bool,
    auto_budget: int,
    user_specified: bool,
) -> None:
    """Warn or exit when task sequences may not fit the model positional budget."""
    task_seq_len = cfg.seq_len
    headroom = model_max_seq_len - task_seq_len

    if task_seq_len > model_max_seq_len:
        text = (
            "sequence length budget exceeded: "
            f"task worst-case is {task_seq_len} tokens "
            f"(max_len={cfg.max_len}, max_value={cfg.max_value}) "
            f"but model max_seq_len is {model_max_seq_len}. "
            f"Increase --max-seq-len (auto would be {auto_budget}) "
            f"or reduce --max-len / --max-value."
        )
        emit(console, plain=plain, text=text, rich=f"[bold red]{text}[/bold red]")
        raise SystemExit(1)

    if user_specified and model_max_seq_len < auto_budget:
        text = (
            f"warning: --max-seq-len {model_max_seq_len} is below the auto budget "
            f"{auto_budget} (headroom {headroom} tokens above task worst-case "
            f"{task_seq_len})."
        )
        emit(console, plain=plain, text=text, rich=f"[yellow]{text}[/yellow]")
    elif headroom < MAX_SEQ_LEN_SLACK:
        text = (
            f"warning: tight sequence budget: only {headroom} tokens headroom between "
            f"task worst-case ({task_seq_len}) and model max_seq_len ({model_max_seq_len})."
        )
        emit(console, plain=plain, text=text, rich=f"[yellow]{text}[/yellow]")


def format_training_command(args: argparse.Namespace) -> str:
    """Rebuild argv as a copy-pasteable command using long options only."""
    script = Path(sys.argv[0]).name
    options = [
        f"--steps {args.steps}",
        f"--batch-size {args.batch_size}",
        f"--min-len {args.min_len}",
        f"--max-len {args.max_len}",
        f"--max-value {args.max_value}",
        f"--lr {args.lr}",
        f"--val-size {args.val_size}",
        f"--train-seed {args.train_seed}",
        f"--val-seed {args.val_seed}",
        f"--eval-every {args.eval_every}",
        f"--checkpoint-every {args.checkpoint_every}",
        f"--logdir {args.logdir}",
        f"--embed-size {args.embed_size}",
        f"--hidden-size {args.hidden_size}",
        f"--num-layers {args.num_layers}",
        f"--num-heads {args.num_heads}",
        f"--dropout {args.dropout}",
        f"--backend {backend_from_args(args).value}",
    ]
    if args.max_seq_len is not None:
        options.insert(-1, f"--max-seq-len {args.max_seq_len}")
    if args.compile:
        options.insert(-1, "--compile")
        if args.compile_mode is not None:
            options.insert(-1, f"--compile-mode {args.compile_mode}")
    if args.no_pad_to_max:
        options.insert(-1, "--no-pad-to-max")
    if args.no_tensorboard:
        options.append("--no-tensorboard")
    if args.plain:
        options.append("--plain")
    if args.timing:
        options.append("--timing")
    if args.amp != "off":
        options.append(f"--amp {args.amp}")
    if args.batch_workers != 0:
        options.append(f"--batch-workers {args.batch_workers}")
    if args.prefetch_batches != 2:
        options.append(f"--prefetch-batches {args.prefetch_batches}")
    if args.exact_match_every > 0:
        idx = options.index(f"--eval-every {args.eval_every}") + 1
        options.insert(idx, f"--exact-match-every {args.exact_match_every}")
    if args.profile or args.profile_dir is not None:
        profile_dir = resolve_profile_dir(
            enabled=True,
            profile_dir=args.profile_dir,
            logdir=args.logdir,
        )
        if args.profile_dir is not None:
            options.append(f"--profile-dir {profile_dir}")
        else:
            options.append("--profile")
        if args.profile_wait != 1:
            options.append(f"--profile-wait {args.profile_wait}")
        if args.profile_warmup != 1:
            options.append(f"--profile-warmup {args.profile_warmup}")
        if args.profile_active != 10:
            options.append(f"--profile-active {args.profile_active}")
        if args.profile_repeat != 1:
            options.append(f"--profile-repeat {args.profile_repeat}")
        if args.profile_memory:
            options.append("--profile-memory")
        if args.profile_stack:
            options.append("--profile-stack")
    lines = [f"python {script} \\"]
    lines.extend(f"  {opt} \\" for opt in options[:-1])
    lines.append(f"  {options[-1]}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.min_len > args.max_len:
        raise SystemExit(f"min_len ({args.min_len}) must be <= max_len ({args.max_len})")
    if args.checkpoint_every < 0:
        raise SystemExit(f"checkpoint_every must be >= 0, got {args.checkpoint_every}")
    if args.exact_match_every < 0:
        raise SystemExit(
            f"exact_match_every must be >= 0, got {args.exact_match_every}"
        )
    if args.profile_wait < 0:
        raise SystemExit(f"profile_wait must be >= 0, got {args.profile_wait}")
    if args.profile_warmup < 0:
        raise SystemExit(f"profile_warmup must be >= 0, got {args.profile_warmup}")
    if args.profile_active < 1:
        raise SystemExit(f"profile_active must be >= 1, got {args.profile_active}")
    if args.profile_repeat < 1:
        raise SystemExit(f"profile_repeat must be >= 1, got {args.profile_repeat}")
    profile_dir = resolve_profile_dir(
        enabled=args.profile or args.profile_dir is not None,
        profile_dir=args.profile_dir,
        logdir=args.logdir,
    )
    if profile_dir is not None and args.steps < (
        args.profile_wait + args.profile_warmup + args.profile_active
    ) * args.profile_repeat:
        raise SystemExit(
            "steps must cover at least one full profiler cycle "
            f"(wait+warmup+active)*repeat = "
            f"({args.profile_wait}+{args.profile_warmup}+{args.profile_active})"
            f"*{args.profile_repeat}"
        )
    if args.batch_workers < -1:
        raise SystemExit(f"batch_workers must be >= -1, got {args.batch_workers}")
    if args.prefetch_batches < 1:
        raise SystemExit(f"prefetch_batches must be >= 1, got {args.prefetch_batches}")
    if args.max_seq_len is not None and args.max_seq_len < 1:
        raise SystemExit(f"max_seq_len must be >= 1, got {args.max_seq_len}")
    cfg = SortTaskConfig(
        min_len=args.min_len,
        max_len=args.max_len,
        max_value=args.max_value,
    )
    if args.embed_size % args.num_heads != 0:
        raise SystemExit(
            f"embed_size ({args.embed_size}) must be divisible by num_heads ({args.num_heads})"
        )
    model_config = ModelConfig(
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
    )
    auto_budget = auto_max_seq_len(cfg)
    model_max_seq_len = model_config.resolved_max_seq_len(cfg)
    pad_to_task_max = resolve_pad_to_task_max(args, cfg)
    device = resolve_device(backend_from_args(args))
    resolve_amp_dtype(device, args.amp)
    model = model_config.build(cfg)
    model.to(device)
    model = maybe_compile_model(
        model,
        enabled=args.compile,
        mode=args.compile_mode,
        device=device,
    )
    console = make_console(plain=args.plain)
    warn_max_seq_len_budget(
        console,
        cfg,
        model_max_seq_len,
        plain=args.plain,
        auto_budget=auto_budget,
        user_specified=args.max_seq_len is not None,
    )
    if pad_to_task_max:
        emit(
            console,
            plain=args.plain,
            text=f"batch padding: training sequences padded to task_seq_len={cfg.seq_len}",
            rich=f"[dim]batch padding:[/dim] training sequences padded to task_seq_len={cfg.seq_len}",
        )
    batch_workers = resolve_batch_workers(args.batch_workers)
    if batch_workers > 0:
        ring_capacity = args.prefetch_batches * batch_workers
        emit(
            console,
            plain=args.plain,
            text=(
                f"data pipeline: DataLoader workers={batch_workers} "
                f"prefetch_batches={args.prefetch_batches} "
                f"(ring capacity {ring_capacity})"
            ),
        )
    warn_compile_settings(
        console,
        cfg,
        plain=args.plain,
        compile_enabled=args.compile,
        pad_to_task_max=pad_to_task_max,
    )
    emit(
        console,
        plain=args.plain,
        text=(
            f"len=[{cfg.min_len},{cfg.max_len}] max_value={cfg.max_value} "
            f"task_seq_len={cfg.seq_len} model_max_seq_len={model.max_seq_len} "
            f"vocab={cfg.vocab_size} train_seed={args.train_seed} val_seed={args.val_seed}"
        ),
    )
    compile_label = "off"
    if args.compile:
        mode = args.compile_mode or "default"
        compile_label = f"on ({mode})"
    emit(
        console,
        plain=args.plain,
        text=(
            f"model embed={model_config.embed_size} hidden={model_config.hidden_size} "
            f"layers={model_config.num_layers} heads={model_config.num_heads} "
            f"dropout={model_config.dropout}  compile={compile_label}"
        ),
    )
    emit(
        console,
        plain=args.plain,
        text=(
            f"backend={backend_from_args(args).value}  device={device}  "
            f"amp={args.amp}  "
            f"available={[b.value for b in available_backends()]}"
        ),
    )
    emit(console, plain=args.plain, text="command:", rich="[dim]command:[/dim]")
    emit(console, plain=args.plain, text=format_training_command(args))
    SortTrainer(
        model,
        cfg,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        train_seed=args.train_seed,
        val_size=args.val_size,
        val_seed=args.val_seed,
        eval_every=args.eval_every,
        exact_match_every=args.exact_match_every,
        checkpoint_every=args.checkpoint_every,
        device=device,
        logdir=None if args.no_tensorboard else args.logdir,
        model_config=model_config,
        pad_to_task_max=pad_to_task_max,
        plain=args.plain,
        timing=args.timing,
        compile_enabled=args.compile,
        amp=args.amp,
        profile_dir=profile_dir,
        profile_wait=args.profile_wait,
        profile_warmup=args.profile_warmup,
        profile_active=args.profile_active,
        profile_repeat=args.profile_repeat,
        profile_memory=args.profile_memory,
        profile_stack=args.profile_stack,
        batch_workers=args.batch_workers,
        prefetch_batches=args.prefetch_batches,
    ).run()


if __name__ == "__main__":
    main()
