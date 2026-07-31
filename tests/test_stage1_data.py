from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from critical_ising.stage1_data import (
    DEFAULT_CRITICAL_BETA,
    ParentPool,
    apply_d4,
    assert_disjoint_splits,
    discover_default_sources,
    inspect_parent_source,
    spins_to_tokens,
    tokens_to_spins,
)


def _write_parent(
    path: Path,
    *,
    chain: int,
    seed: int,
    n_samples: int = 3,
    length: int = 6,
) -> None:
    grid = np.indices((length, length)).sum(axis=0)
    first = np.where(grid % 2 == 0, -1, 1).astype(np.int8)
    spins = np.stack(
        [first if index % 2 == 0 else -first for index in range(n_samples)]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        spins=spins,
        beta=np.float64(DEFAULT_CRITICAL_BETA),
        length=np.int32(length),
        chain=np.int32(chain),
        seed=np.uint32(seed),
    )


def _parent_path(root: Path, run: str, chain: int, length: int = 6) -> Path:
    return (
        root
        / "outputs"
        / run
        / "samples"
        / f"critical_beta0.44068679_L{length}_chain{chain}.npz"
    )


def test_default_discovery_splits_complete_parent_chains(tmp_path: Path) -> None:
    for chain in range(4):
        _write_parent(
            _parent_path(tmp_path, "stage0_local", chain),
            chain=chain,
            seed=100 + chain,
        )
        _write_parent(
            _parent_path(tmp_path, "stage0_l512_extension", chain),
            chain=chain,
            seed=200 + chain,
        )

    splits = discover_default_sources(tmp_path, length=6)

    assert [source.chain for source in splits["train"]] == [0, 1, 2]
    assert [source.chain for source in splits["val"]] == [3]
    assert [source.chain for source in splits["test"]] == [0, 1, 2, 3]
    assert all(source.n_samples == 3 for sources in splits.values() for source in sources)
    assert all(
        source.source_run in source.split_key
        and f"chain={source.chain}" in source.split_key
        and f"seed={source.seed}" in source.split_key
        for sources in splits.values()
        for source in sources
    )
    assert_disjoint_splits(splits)


def test_split_validation_rejects_reused_parent_seed(tmp_path: Path) -> None:
    path = _parent_path(tmp_path, "run", chain=0)
    _write_parent(path, chain=0, seed=17)
    train = inspect_parent_source(path, source_run="run", split="train")
    val = replace(
        train,
        source_run="renamed-run",
        path=tmp_path / "renamed.npz",
        split="val",
    )

    with pytest.raises(ValueError, match="seed 17 is reused"):
        assert_disjoint_splits({"train": [train], "val": [val]})


def test_seeded_batches_are_reproducible_and_map_spin_tokens(tmp_path: Path) -> None:
    path = _parent_path(tmp_path, "run", chain=0)
    _write_parent(path, chain=0, seed=31, n_samples=1, length=6)
    source = inspect_parent_source(path, source_run="run", split="train")

    first = ParentPool(
        [source],
        seed=42,
        augment_d4=True,
        global_spin_flip=True,
    ).sample_batch(batch_size=5, crop_size=4)
    second = ParentPool(
        [source],
        seed=42,
        augment_d4=True,
        global_spin_flip=True,
    ).sample_batch(batch_size=5, crop_size=4)

    np.testing.assert_array_equal(first.tokens, second.tokens)
    np.testing.assert_array_equal(first.parent_indices, second.parent_indices)
    np.testing.assert_array_equal(first.top, second.top)
    np.testing.assert_array_equal(first.left, second.left)
    np.testing.assert_array_equal(first.d4_index, second.d4_index)
    np.testing.assert_array_equal(first.spin_flipped, second.spin_flipped)
    assert first.tokens.dtype == np.uint8
    assert set(np.unique(first.tokens)) == {0, 1}
    np.testing.assert_array_equal(
        spins_to_tokens(tokens_to_spins(first.tokens)),
        first.tokens,
    )


def test_d4_contains_the_eight_square_symmetries() -> None:
    array = np.arange(9).reshape(3, 3)
    transformed = [apply_d4(array, index) for index in range(8)]

    np.testing.assert_array_equal(transformed[0], array)
    np.testing.assert_array_equal(transformed[1], np.rot90(array))
    np.testing.assert_array_equal(transformed[4], np.fliplr(array))
    assert len({item.tobytes() for item in transformed}) == 8


def test_fixed_evaluation_crops_are_reproducible_and_chain_balanced(
    tmp_path: Path,
) -> None:
    sources = []
    for chain, n_samples in ((0, 5), (1, 3), (2, 4)):
        path = _parent_path(tmp_path, "eval", chain)
        _write_parent(
            path,
            chain=chain,
            seed=500 + chain,
            n_samples=n_samples,
        )
        sources.append(
            inspect_parent_source(path, source_run="eval", split="test")
        )

    pool = ParentPool(sources, seed=999)
    first = pool.fixed_evaluation_crops(
        crop_size=4,
        seed=73,
        max_parents=6,
    )
    second = pool.fixed_evaluation_crops(
        crop_size=4,
        seed=73,
        max_parents=6,
    )

    np.testing.assert_array_equal(first.tokens, second.tokens)
    np.testing.assert_array_equal(first.parent_indices, second.parent_indices)
    np.testing.assert_array_equal(first.top, second.top)
    np.testing.assert_array_equal(first.left, second.left)
    assert set(Counter(first.source_keys).values()) == {2}
    assert len(set(zip(first.source_keys, first.parent_indices, strict=True))) == 6
    assert np.all(first.top >= 0) and np.all(first.top <= 2)
    assert np.all(first.left >= 0) and np.all(first.left <= 2)
