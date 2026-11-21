"""Sample attention rows and summarize their distance profiles."""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Any, Iterator

import matplotlib.pyplot as plt
import numpy as np
import torch


def attention_shells(
    q: torch.Tensor,
    k: torch.Tensor,
    indices: torch.Tensor,
    width: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum softmax probabilities by rounded-Euclidean shell over selected queries.

    q and k have shape (heads, W*W, channels) after RoPE. The softmax uses
    every key, including the query itself, before distance binning.
    """
    key_indices = torch.arange(width * width, device=q.device)
    key_y, key_x = key_indices // width, key_indices % width
    n_bins = round(math.sqrt(2) * (width - 1)) + 1
    counts = torch.zeros(n_bins, dtype=torch.int64, device=q.device)
    mass = torch.zeros((q.shape[0], n_bins), dtype=torch.float32, device=q.device)
    with torch.autocast(device_type=q.device.type, enabled=False):
        keys = k.float().transpose(-2, -1)
        for query_indices in indices.split(chunk_size):
            dy = query_indices[:, None] // width - key_y
            dx = query_indices[:, None] % width - key_x
            shells = (dy.square() + dx.square()).float().sqrt().round().long().flatten()
            scores = q.index_select(1, query_indices).float() @ keys
            probabilities = (scores / math.sqrt(q.shape[-1])).softmax(dim=-1)
            counts.scatter_add_(0, shells, torch.ones_like(shells))
            mass.scatter_add_(
                1, shells.expand(q.shape[0], -1), probabilities.flatten(1)
            )
    return mass.cpu().numpy(), counts.cpu().numpy()


class AttentionDistanceProbe:
    def __init__(
        self, *, width: int, coordinate_scale: float, seed: int, queries: int, chunk_size: int
    ) -> None:
        self.width = width
        self.coordinate_scale = coordinate_scale
        self.rng_by_source = {
            "masked MC": np.random.default_rng(seed),
            "reverse sampler": np.random.default_rng(seed + 1),
        }
        self.queries = queries
        self.chunk_size = chunk_size
        self.totals: dict[tuple[str, float, int], tuple[np.ndarray, np.ndarray, int]] = {}

    def rows(self) -> list[dict[str, Any]]:
        rows = []
        for (source, t, layer), (mass, counts, n_queries) in self.totals.items():
            for head, head_mass in enumerate(mass):
                for r in np.flatnonzero(counts):
                    rows.append({
                        "source": source, "t": t, "layer": layer, "head": head,
                        "r": int(r), "encoded_r_bin_center": r * self.coordinate_scale,
                        "query_count": n_queries, "pair_count": int(counts[r]),
                        "mean_weight_per_key": head_mass[r] / counts[r],
                        "mean_mass_per_query": head_mass[r] / n_queries,
                    })
        return rows

    @contextmanager
    def capture(
        self, model: torch.nn.Module, tokens: torch.Tensor, *, source: str, t: float
    ) -> Iterator[None]:
        """Collect queries at masked sites from one denoising forward."""
        mask = tokens.flatten(1).eq(model.config.mask_token).cpu().numpy()
        rng = self.rng_by_source[source]
        query_sets = []
        for field in mask:
            eligible = np.flatnonzero(field)
            chosen = rng.choice(eligible, min(len(eligible), self.queries), replace=False)
            query_sets.append(torch.as_tensor(chosen, dtype=torch.long, device=tokens.device))
        n_queries = sum(len(query_indices) for query_indices in query_sets)
        if not n_queries:
            yield
            return

        def hook_for_layer(layer: int):
            def hook(_module, _inputs, output):
                q, k = output
                totals = [
                    attention_shells(q[i], k[i], indices, self.width, self.chunk_size)
                    for i, indices in enumerate(query_sets) if len(indices)
                ]
                mass = np.sum([item[0] for item in totals], axis=0, dtype=np.float64)
                counts = np.sum([item[1] for item in totals], axis=0)
                key = (source, t, layer)
                if key in self.totals:
                    prior_mass, prior_counts, prior_queries = self.totals[key]
                    mass += prior_mass
                    counts += prior_counts
                else:
                    prior_queries = 0
                self.totals[key] = (mass, counts, prior_queries + n_queries)
            return hook

        handles = [
            block.attention.rope.register_forward_hook(hook_for_layer(layer))
            for layer, block in enumerate(model.blocks)
        ]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


def attention_decay_fits(
    rows: list[dict[str, Any]], r_min: int, r_max: int
) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["source"], row["t"], row["layer"], row["head"])
        groups.setdefault(key, []).append(row)
    fits = []
    for (source, t, layer, head), group in groups.items():
        valid = [
            row for row in group
            if r_min <= row["r"] <= r_max and row["mean_weight_per_key"] > 0
        ]
        fit = {
            "source": source, "t": t, "layer": layer, "head": head,
            "r_min": r_min, "r_max": r_max, "n_shells": len(valid),
            "power_exponent": None, "exponential_rate": None,
            "power_rmse_log_weight": None, "exponential_rmse_log_weight": None,
        }
        if len(valid) >= 6:
            r = np.array([row["r"] for row in valid])
            log_weight = np.log([row["mean_weight_per_key"] for row in valid])
            for name, rate_key, x in (
                ("power", "power_exponent", np.log(r)),
                ("exponential", "exponential_rate", r),
            ):
                slope, intercept = np.linalg.lstsq(
                    np.column_stack((x, np.ones_like(x))), log_weight, rcond=None
                )[0]
                # Compare both models on the same response and force non-increasing fits.
                if slope > 0:
                    slope, intercept = 0.0, float(log_weight.mean())
                error = log_weight - (slope * x + intercept)
                fit[rate_key] = float(-slope)
                fit[f"{name}_rmse_log_weight"] = float(np.sqrt(np.mean(error**2)))
        fits.append(fit)
    return fits


def plot_attention(
    rows: list[dict[str, Any]], *, width: int, scale: float, r_max: int, stem: Path
) -> None:
    if not rows:
        return
    profiles: dict[tuple, list[float]] = {}
    for row in rows:
        if 1 <= row["r"] <= r_max:
            key = (row["source"], row["t"], row["layer"], row["r"])
            profiles.setdefault(key, []).append(row["mean_weight_per_key"] * width**2)
    sources = list(dict.fromkeys(row["source"] for row in rows))
    levels = {source: sorted({row["t"] for row in rows if row["source"] == source})
              for source in sources}
    n_columns = max(map(len, levels.values()))
    fig, axes = plt.subplots(len(sources), n_columns, squeeze=False,
                             figsize=(4.2 * n_columns, 3.4 * len(sources)))
    for axes_row, source in zip(axes, sources, strict=True):
        for column, ax in enumerate(axes_row):
            if column >= len(levels[source]):
                ax.set_visible(False)
                continue
            t = levels[source][column]
            for layer in sorted({row["layer"] for row in rows}):
                points = sorted(
                    (r, np.mean(values)) for (src, noise, lyr, r), values in profiles.items()
                    if (src, noise, lyr) == (source, t, layer) and np.mean(values) > 0
                )
                if points:
                    r, y = zip(*points)
                    ax.loglog(r, y, label=f"Layer {layer + 1}")
            ax.axhline(1, color="0.5", linestyle=":", label="Uniform")
            ax.set(title=f"{source}, t={t:.3g}", xlabel="Lattice distance r",
                   ylabel="Mean per-key attention / uniform")
            ax.grid(alpha=0.2, which="both")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Stage 3 attention by distance | W={width} | RoPE scale={scale:g}")
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
