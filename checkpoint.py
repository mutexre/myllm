"""Save and load sort-task LM checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from lm import LM
from sort_data import SortTaskConfig

COMPILED_STATE_PREFIX = "_orig_mod."


def model_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Checkpoint weights from the underlying module (not torch.compile wrappers)."""
    base = getattr(model, "_orig_mod", model)
    return base.state_dict()


def normalize_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip torch.compile's _orig_mod. prefix and migrate legacy attention keys."""
    if any(key.startswith(COMPILED_STATE_PREFIX) for key in state_dict):
        state_dict = {
            (
                key.removeprefix(COMPILED_STATE_PREFIX)
                if key.startswith(COMPILED_STATE_PREFIX)
                else key
            ): value
            for key, value in state_dict.items()
        }
    return migrate_multihead_attention_keys(state_dict)


def migrate_multihead_attention_keys(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Map nn.MultiheadAttention weights to CausalSelfAttention (qkv linear)."""
    if not any(".self_attn.in_proj_weight" in key for key in state_dict):
        return state_dict

    migrated: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if ".self_attn.in_proj_weight" in key:
            migrated[key.replace("in_proj_weight", "qkv.weight")] = value
        elif ".self_attn.in_proj_bias" in key:
            migrated[key.replace("in_proj_bias", "qkv.bias")] = value
        else:
            migrated[key] = value
    return migrated

MIN_MAX_SEQ_LEN = 128
MAX_SEQ_LEN_SLACK = 8


def auto_max_seq_len(task: SortTaskConfig) -> int:
    """Default positional budget: floor plus slack above worst-case task length."""
    return max(MIN_MAX_SEQ_LEN, task.seq_len + MAX_SEQ_LEN_SLACK)


@dataclass(frozen=True)
class ModelConfig:
    embed_size: int = 64
    num_heads: int = 4
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    max_seq_len: int | None = None

    def resolved_max_seq_len(self, task: SortTaskConfig) -> int:
        if self.max_seq_len is None:
            return auto_max_seq_len(task)
        return self.max_seq_len

    def build(self, task: SortTaskConfig) -> LM:
        return LM(
            vocab_size=task.vocab_size,
            embed_size=self.embed_size,
            num_heads=self.num_heads,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            max_seq_len=self.resolved_max_seq_len(task),
        )


@dataclass(frozen=True)
class SortCheckpoint:
    step: int
    model_state: dict[str, torch.Tensor]
    model_config: ModelConfig
    task_config: SortTaskConfig
    metrics: dict[str, float] | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": self.step,
            "model_state": self.model_state,
            "model_config": asdict(self.model_config),
            "task_config": asdict(self.task_config),
            "metrics": self.metrics,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path | str, *, map_location: str | torch.device = "cpu") -> SortCheckpoint:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        return cls(
            step=payload["step"],
            model_state=payload["model_state"],
            model_config=ModelConfig(**payload["model_config"]),
            task_config=SortTaskConfig.from_stored(payload["task_config"]),
            metrics=payload.get("metrics"),
        )

    def load_model(self, device: torch.device | str) -> tuple[LM, SortTaskConfig]:
        model = self.model_config.build(self.task_config)
        model.load_state_dict(normalize_state_dict(self.model_state))
        model.to(device)
        model.eval()
        return model, self.task_config
