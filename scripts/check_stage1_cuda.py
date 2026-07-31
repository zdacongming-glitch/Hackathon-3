#!/usr/bin/env python
"""Verify CUDA and probe Stage 1 forward/backward memory by lattice size."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch

from critical_ising.masked_generation import (
    corrupt_tokens,
    masked_loss_and_accuracy,
)
from critical_ising.masked_transformer import (
    MaskedSpinTransformer,
    MaskedTransformerConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[32, 48, 64],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"torch={torch.__version__}")
    print(f"cuda_build={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        return 2
    device = torch.device("cuda")
    print(f"device={torch.cuda.get_device_name(device)}")
    model = MaskedSpinTransformer(
        MaskedTransformerConfig(
            n_layer=4,
            n_head=4,
            n_embd=64,
            dropout=0.0,
        )
    ).to(device)
    model.train()
    configured_batches = {32: 4, 48: 2, 64: 1}
    any_failure = False
    for width in args.sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        batch_size = configured_batches.get(width, 1)
        clean = torch.randint(
            0,
            2,
            (batch_size, width, width),
            device=device,
        )
        corrupted, mask = corrupt_tokens(clean, 0.5)
        started = time.perf_counter()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(corrupted)
                loss, _ = masked_loss_and_accuracy(logits, clean, mask)
            loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            print(
                f"W={width}: pass, seconds={time.perf_counter() - started:.3f}, "
                f"peak_mb={torch.cuda.max_memory_allocated(device) / 1024**2:.1f}"
            )
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"W={width}: CUDA OOM")
            any_failure = True
    return 2 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
