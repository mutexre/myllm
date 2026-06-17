"""Evaluation for the sort-by-LM task."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from lm import LM
from sort_data import SortChar, SortValSet


@dataclass(frozen=True)
class SortMetrics:
    val_loss: float
    suffix_token_acc: float
    exact_match: float | None = None


def parse_int_list(text: str) -> list[int]:
    text = text.strip()
    if not text:
        return []
    values: list[int] = []
    for part in text.split():
        cleaned = part.strip("|")
        if not cleaned:
            continue
        try:
            values.append(int(cleaned))
        except ValueError:
            continue
    return values


@torch.inference_mode()
def greedy_generate_suffix(
    model: LM,
    prompt_text: str,
    *,
    suffix_token_budget: int,
    device: torch.device | str,
) -> str:
    device = torch.device(device)
    model.eval()
    prompt_ids = torch.tensor(
        [SortChar.encode(prompt_text)],
        dtype=torch.long,
        device=device,
    )
    prompt_len = prompt_ids.size(1)
    for _ in range(suffix_token_budget):
        logits = model(prompt_ids)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        prompt_ids = torch.cat([prompt_ids, next_id], dim=1)
    generated = prompt_ids[0, prompt_len:]
    return SortChar.decode(generated).strip()


class SortEvaluator:
    def __init__(
        self,
        model: LM,
        val: SortValSet,
        device: torch.device | str,
    ) -> None:
        self.model = model
        self.val = val
        self.device = torch.device(device)

    @torch.inference_mode()
    def evaluate(self, *, include_exact_match: bool = True) -> SortMetrics:
        return SortMetrics(
            val_loss=self._eval_loss(),
            suffix_token_acc=self._eval_suffix_token_accuracy(),
            exact_match=self._eval_exact_match() if include_exact_match else None,
        )

    @torch.inference_mode()
    def _greedy_generate_suffix(self, prompt_text: str, array_len: int) -> str:
        return greedy_generate_suffix(
            self.model,
            prompt_text,
            suffix_token_budget=self.val.cfg.suffix_token_len_for(array_len),
            device=self.device,
        )

    @torch.inference_mode()
    def _eval_loss(self) -> float:
        self.model.eval()
        tokens = self.val.tokens.to(self.device)
        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]
        logits = self.model(inputs)
        loss = self.model.loss(logits, targets, loss_mask=self.val.loss_mask.to(self.device))
        return float(loss)

    @torch.inference_mode()
    def _eval_suffix_token_accuracy(self) -> float:
        self.model.eval()
        tokens = self.val.tokens.to(self.device)
        mask = self.val.loss_mask.to(self.device)
        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]
        logits = self.model(inputs)
        preds = logits.argmax(dim=-1)
        correct = (preds == targets) & mask
        denom = mask.sum().clamp_min(1)
        return float(correct.sum() / denom)

    @torch.inference_mode()
    def _eval_exact_match(self) -> float:
        self.model.eval()
        matches = 0
        for unsorted, expected in zip(self.val.unsorted, self.val.sorted_vals):
            prompt = self.val.cfg.format_prompt(list(unsorted))
            suffix = self._greedy_generate_suffix(prompt, len(unsorted))
            predicted = parse_int_list(suffix)
            if predicted == list(expected):
                matches += 1
        return matches / len(self.val)
