import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import Optimizer


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention via scaled_dot_product_attention."""

    def __init__(self, embed_size: int, num_heads: int, dropout: float):
        super().__init__()
        if embed_size % num_heads != 0:
            raise ValueError(
                f"embed_size ({embed_size}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads
        self.qkv = nn.Linear(embed_size, 3 * embed_size)
        self.out_proj = nn.Linear(embed_size, embed_size)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_sdpa_causal: bool,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        sdpa_mask = None if use_sdpa_causal else attn_mask
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=use_sdpa_causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.out_proj(attn_out)


class TransformerBlock(nn.Module):
    def __init__(self, embed_size: int, num_heads: int, hidden_size: int, dropout: float):
        super().__init__()
        self.self_attn = CausalSelfAttention(embed_size, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_sdpa_causal: bool,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm_x = self.norm1(x)
        attn_out = self.self_attn(
            norm_x,
            use_sdpa_causal=use_sdpa_causal,
            attn_mask=attn_mask,
        )
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x


class LM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_size: int,
        num_heads: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.token_embed = nn.Embedding(vocab_size, embed_size)
        self.pos_embed = nn.Embedding(max_seq_len, embed_size)
        self.blocks = nn.ModuleList(
            TransformerBlock(embed_size, num_heads, hidden_size, dropout)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(embed_size)
        self.fc = nn.Linear(embed_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self._attn_mask_cache: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}

    def _causal_attn_mask(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (seq_len, str(device), dtype)
        cached = self._attn_mask_cache.get(key)
        if cached is not None:
            return cached
        mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len,
            device=device,
            dtype=dtype,
        )
        self._attn_mask_cache[key] = mask
        return mask

    def _use_sdpa_causal(self, device: torch.device) -> bool:
        """CUDA uses fused is_causal SDPA; MPS/CPU keep the explicit mask path."""
        return device.type == "cuda"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.max_seq_len:
            raise ValueError(
                f"sequence length {x.size(1)} exceeds max_seq_len {self.max_seq_len}"
            )

        positions = torch.arange(x.size(1), device=x.device)
        x = self.token_embed(x) + self.pos_embed(positions)
        x = self.dropout(x)

        use_sdpa_causal = self._use_sdpa_causal(x.device)
        attn_mask = None
        if not use_sdpa_causal:
            # Explicit mask required on MPS (is_causal=True alone is not enough).
            attn_mask = self._causal_attn_mask(x.size(1), x.device, x.dtype)

        for block in self.blocks:
            x = block(
                x,
                use_sdpa_causal=use_sdpa_causal,
                attn_mask=attn_mask,
            )

        x = self.norm(x)
        return self.fc(x)

    def loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        loss_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Next-token cross-entropy. logits (B, T, V), targets (B, T)."""
        if loss_mask is None:
            return F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        if loss_mask.shape != targets.shape:
            raise ValueError("loss_mask must match targets shape (B, T)")

        logits_flat = logits[loss_mask]
        targets_flat = targets[loss_mask]
        return F.cross_entropy(logits_flat, targets_flat)

    def training_step(
        self,
        tokens: torch.Tensor,
        optimizer: Optimizer,
        *,
        loss_mask: torch.Tensor | None = None,
        amp_dtype: torch.dtype | None = None,
        scaler: GradScaler | None = None,
        device_type: str = "cpu",
    ) -> torch.Tensor:
        """
        One causal LM step on token batch (B, T).
        Predicts token[t+1] from prefix ending at t.
        """
        if tokens.size(1) < 2:
            raise ValueError("tokens must have sequence length >= 2")

        self.train()
        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with autocast(
            device_type=device_type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            logits = self(inputs)
            loss = self.loss(logits, targets, loss_mask=loss_mask)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        return loss.detach()
