"""A small bidirectional Transformer for masked Ising-spin reconstruction.

The model deliberately has no learned absolute-position table and therefore no
configured maximum lattice size.  Spatial information enters attention through
axial two-dimensional rotary position embeddings (2D RoPE).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MaskedTransformerConfig:
    """Configuration for :class:`MaskedSpinTransformer`."""

    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    bias: bool = True
    mlp_ratio: int = 4
    rope_base: float = 10_000.0
    vocab_size: int = 3
    mask_token: int = 2
    rope_coordinate_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_head < 1:
            raise ValueError("n_head must be positive")
        if self.n_embd < 1 or self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be positive and divisible by n_head")
        head_dim = self.n_embd // self.n_head
        if head_dim % 4 != 0:
            raise ValueError(
                "Each attention head must be divisible by 4 so row and column "
                "RoPE each receive an even number of channels"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.mlp_ratio < 1:
            raise ValueError("mlp_ratio must be positive")
        if self.rope_base <= 1.0:
            raise ValueError("rope_base must be greater than 1")
        if not math.isfinite(self.rope_coordinate_scale) or self.rope_coordinate_scale <= 0:
            raise ValueError("rope_coordinate_scale must be finite and positive")
        if self.vocab_size != 3:
            raise ValueError("the Stage 1 vocabulary is fixed to {spin-, spin+, mask}")
        if self.mask_token != 2:
            raise ValueError("mask_token must be 2 and distinct from spin tokens 0/1")


def _apply_1d_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Rotate adjacent channel pairs using the supplied one-dimensional positions."""

    angles = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack(
        (x_even * cos - x_odd * sin, x_even * sin + x_odd * cos),
        dim=-1,
    )
    return rotated.flatten(start_dim=-2)


class AxialRoPE2D(nn.Module):
    """Apply independent rotary embeddings to row and column channel halves."""

    def __init__(
        self, head_dim: int, base: float, coordinate_scale: float = 1.0
    ) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for axial 2D RoPE")
        self.head_dim = head_dim
        self.axis_dim = head_dim // 2
        self.coordinate_scale = coordinate_scale
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, self.axis_dim, 2, dtype=torch.float32)
                / self.axis_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        height: int,
        width: int,
        coordinate_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.shape != k.shape:
            raise ValueError("q and k must have the same shape")
        if q.shape[-2] != height * width or q.shape[-1] != self.head_dim:
            raise ValueError("q/k shape is incompatible with the lattice dimensions")

        device = q.device
        scale = self.coordinate_scale if coordinate_scale is None else coordinate_scale
        # Like nanoinfra's spatial RoPE, apply rotary frequencies to real-valued
        # axis coordinates. The scale changes position phases, not the spin data.
        row_positions = (
            torch.arange(height, device=device, dtype=torch.float32)
            .repeat_interleave(width) * scale
        )
        col_positions = (
            torch.arange(width, device=device, dtype=torch.float32)
            .repeat(height) * scale
        )

        def rotate(x: torch.Tensor) -> torch.Tensor:
            row = _apply_1d_rope(
                x[..., : self.axis_dim],
                row_positions,
                self.inv_freq,
            )
            col = _apply_1d_rope(
                x[..., self.axis_dim :],
                col_positions,
                self.inv_freq,
            )
            return torch.cat((row, col), dim=-1)

        return rotate(q), rotate(k)


class BidirectionalSelfAttention(nn.Module):
    """Full self-attention with 2D RoPE and no causal mask."""

    def __init__(self, config: MaskedTransformerConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd,
            bias=config.bias,
        )
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.rope = AxialRoPE2D(
            self.head_dim, config.rope_base, config.rope_coordinate_scale
        )

    def forward(
        self, x: torch.Tensor, height: int, width: int, rope_scale: float | None = None
    ) -> torch.Tensor:
        batch, n_tokens, channels = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch,
                n_tokens,
                self.n_head,
                self.head_dim,
            ).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        q, k = self.rope(q, k, height, width, rope_scale)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch,
            n_tokens,
            channels,
        )
        return self.resid_dropout(self.out_proj(attended))


class MLP(nn.Module):
    """NanoGPT-style feed-forward sublayer."""

    def __init__(self, config: MaskedTransformerConfig) -> None:
        super().__init__()
        hidden = config.mlp_ratio * config.n_embd
        self.fc = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.activation = nn.GELU()
        self.out_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.out_proj(self.activation(self.fc(x))))


class TransformerBlock(nn.Module):
    """Pre-layer-normalized attention and MLP residual block."""

    def __init__(self, config: MaskedTransformerConfig) -> None:
        super().__init__()
        self.ln_attention = nn.LayerNorm(config.n_embd)
        self.attention = BidirectionalSelfAttention(config)
        self.ln_mlp = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, height: int, width: int, rope_scale: float | None = None
    ) -> torch.Tensor:
        x = x + self.attention(self.ln_attention(x), height, width, rope_scale)
        return x + self.mlp(self.ln_mlp(x))


class MaskRatioConditioner(nn.Module):
    """Map a continuous corruption level in ``[0, 1]`` to the residual stream."""

    def __init__(self, n_embd: int, bias: bool) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, n_embd, bias=bias),
            nn.SiLU(),
            nn.Linear(n_embd, n_embd, bias=bias),
        )

    def forward(self, mask_ratio: torch.Tensor) -> torch.Tensor:
        return self.network(mask_ratio[:, None])


class MaskedSpinTransformer(nn.Module):
    """Predict binary spins at every site from a partially masked lattice."""

    def __init__(self, config: MaskedTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.mask_conditioner = MaskRatioConditioner(config.n_embd, config.bias)
        self.input_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.output_head = nn.Linear(config.n_embd, 2, bias=False)
        self.apply(self._initialize_weights)
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, parameter in self.named_parameters():
            if name.endswith(("attention.out_proj.weight", "mlp.out_proj.weight")):
                nn.init.normal_(parameter, mean=0.0, std=residual_std)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _mask_ratios(
        self,
        tokens: torch.Tensor,
        mask_ratio: torch.Tensor | float | None,
    ) -> torch.Tensor:
        batch = tokens.shape[0]
        if mask_ratio is None:
            return (tokens == self.config.mask_token).flatten(1).float().mean(dim=1)

        ratios = torch.as_tensor(
            mask_ratio,
            device=tokens.device,
            dtype=torch.float32,
        )
        if ratios.ndim == 0:
            ratios = ratios.expand(batch)
        elif ratios.shape == (batch, 1):
            ratios = ratios[:, 0]
        elif ratios.shape != (batch,):
            raise ValueError("mask_ratio must be scalar, (B,), or (B, 1)")
        if bool(torch.any((ratios < 0.0) | (ratios > 1.0))):
            raise ValueError("mask_ratio values must lie in [0, 1]")
        return ratios

    def forward(
        self,
        tokens: torch.Tensor,
        mask_ratio: torch.Tensor | float | None = None,
        *,
        rope_scale: float | None = None,
    ) -> torch.Tensor:
        """Return spin logits with shape ``(B, H, W, 2)`` for one RoPE scale per batch."""
        if rope_scale is not None and (not math.isfinite(rope_scale) or rope_scale <= 0.0):
            raise ValueError("rope_scale must be finite and positive")

        if tokens.ndim != 3:
            raise ValueError("tokens must have shape (B, H, W)")
        if tokens.shape[0] < 1 or tokens.shape[1] < 1 or tokens.shape[2] < 1:
            raise ValueError("all token dimensions must be positive")
        if tokens.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise TypeError("tokens must have an integer dtype")
        if bool(torch.any((tokens < 0) | (tokens >= self.config.vocab_size))):
            raise ValueError("tokens contain an out-of-vocabulary value")

        batch, height, width = tokens.shape
        ratios = self._mask_ratios(tokens, mask_ratio)
        x = self.token_embedding(tokens.long()).reshape(
            batch,
            height * width,
            self.config.n_embd,
        )
        conditioning = self.mask_conditioner(ratios)[:, None, :]
        x = self.input_dropout(x + conditioning)
        for block in self.blocks:
            x = block(x, height, width, rope_scale)
        logits = self.output_head(self.final_norm(x))
        return logits.view(batch, height, width, 2)


__all__ = [
    "AxialRoPE2D",
    "BidirectionalSelfAttention",
    "MaskedSpinTransformer",
    "MaskedTransformerConfig",
]
