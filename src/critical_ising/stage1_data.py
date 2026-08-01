"""Leakage-safe Stage 1 data access for critical Ising parent configurations.

The independent unit is a Monte Carlo parent chain, not an individual crop.  This
module therefore assigns complete chain files to a split before drawing any crop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import zipfile

import numpy as np


REQUIRED_PARENT_KEYS = frozenset({"spins", "beta", "length", "chain", "seed"})
DEFAULT_CRITICAL_BETA = float(np.log1p(np.sqrt(2.0)) / 2.0)


@dataclass(frozen=True)
class ParentSource:
    """Metadata for one independently simulated parent-chain file."""

    source_run: str
    path: Path
    split: str
    chain: int
    seed: int
    n_samples: int
    length: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path).resolve())
        if not self.source_run:
            raise ValueError("source_run must be non-empty")
        if not self.split:
            raise ValueError("split must be non-empty")
        if self.chain < 0 or self.seed < 0:
            raise ValueError("chain and seed must be non-negative")
        if self.n_samples < 1 or self.length < 1:
            raise ValueError("n_samples and length must be positive")

    @property
    def source_key(self) -> str:
        """Identity of the independent source, including run, chain, and seed."""
        return f"{self.source_run}:chain={self.chain}:seed={self.seed}"

    @property
    def split_key(self) -> str:
        """Split-qualified key suitable for manifests and audit logs."""
        return f"{self.split}:{self.source_key}"

    @property
    def identity(self) -> tuple[str, int, int]:
        return (self.source_run, self.chain, self.seed)


@dataclass(frozen=True)
class CropBatch:
    """A token batch plus enough provenance to audit every crop."""

    tokens: np.ndarray
    source_keys: tuple[str, ...]
    split_keys: tuple[str, ...]
    parent_indices: np.ndarray
    top: np.ndarray
    left: np.ndarray
    d4_index: np.ndarray
    spin_flipped: np.ndarray
    crop_size: int

    def __len__(self) -> int:
        return int(self.tokens.shape[0])


def _spins_header(path: Path) -> tuple[tuple[int, ...], np.dtype]:
    """Read the spins NPY header inside an NPZ without inflating the full array."""
    with zipfile.ZipFile(path) as archive:
        member = "spins.npy"
        if member not in archive.namelist():
            raise ValueError(f"{path} is missing NPZ member {member!r}")
        with archive.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version in {(2, 0), (3, 0)}:
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"unsupported NPY header version {version} in {path}")
    return tuple(int(value) for value in shape), np.dtype(dtype)


def _read_scalar(npz: np.lib.npyio.NpzFile, key: str) -> np.generic:
    value = np.asarray(npz[key])
    if value.ndim != 0:
        raise ValueError(f"NPZ metadata {key!r} must be scalar")
    return value[()]


def inspect_parent_source(
    path: str | Path,
    *,
    source_run: str,
    split: str,
) -> ParentSource:
    """Validate lightweight metadata and construct a :class:`ParentSource`."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)

    with np.load(resolved, allow_pickle=False) as npz:
        missing = REQUIRED_PARENT_KEYS.difference(npz.files)
        if missing:
            raise ValueError(f"{resolved} is missing keys: {sorted(missing)}")
        beta = float(_read_scalar(npz, "beta"))
        length = int(_read_scalar(npz, "length"))
        chain = int(_read_scalar(npz, "chain"))
        seed = int(_read_scalar(npz, "seed"))
    if not np.isfinite(beta):
        raise ValueError(f"{resolved} has a non-finite beta")

    shape, dtype = _spins_header(resolved)
    if len(shape) != 3 or shape[1] != shape[2]:
        raise ValueError(f"{resolved} spins must have shape (n, L, L), got {shape}")
    if shape[1] != length:
        raise ValueError(
            f"{resolved} length metadata {length} disagrees with spins shape {shape}"
        )
    if not np.issubdtype(dtype, np.signedinteger):
        raise ValueError(f"{resolved} spins must use a signed integer dtype")

    return ParentSource(
        source_run=source_run,
        path=resolved,
        split=split,
        chain=chain,
        seed=seed,
        n_samples=shape[0],
        length=length,
    )


def assert_disjoint_splits(
    sources_by_split: Mapping[str, Sequence[ParentSource]],
) -> None:
    """Reject parent identity, seed, path, or split-label overlap.

    Seeds are required to be unique across all sources.  That stricter check catches
    accidental re-use of an identical simulation stream under a renamed run.
    """
    identities: dict[tuple[str, int, int], str] = {}
    seeds: dict[int, str] = {}
    paths: dict[Path, str] = {}
    split_keys: set[str] = set()

    for split, sources in sources_by_split.items():
        for source in sources:
            if source.split != split:
                raise ValueError(
                    f"source {source.source_key} says split={source.split!r}, "
                    f"but is listed under {split!r}"
                )
            if source.split_key in split_keys:
                raise ValueError(f"duplicate split key: {source.split_key}")
            split_keys.add(source.split_key)

            previous = identities.get(source.identity)
            if previous is not None:
                raise ValueError(
                    f"parent identity {source.identity!r} appears in both "
                    f"{previous!r} and {split!r}"
                )
            identities[source.identity] = split

            previous = seeds.get(source.seed)
            if previous is not None:
                raise ValueError(
                    f"Monte Carlo seed {source.seed} is reused in "
                    f"{previous!r} and {split!r}"
                )
            seeds[source.seed] = split

            previous = paths.get(source.path)
            if previous is not None:
                raise ValueError(
                    f"parent path {source.path} appears in both "
                    f"{previous!r} and {split!r}"
                )
            paths[source.path] = split


def _discover_run(
    project_root: Path,
    *,
    source_run: str,
    split_by_chain: Mapping[int, str],
    length: int,
    critical_beta: float,
) -> list[ParentSource]:
    sample_dir = project_root / "outputs" / source_run / "samples"
    if not sample_dir.is_dir():
        raise FileNotFoundError(f"missing Stage 0 sample directory: {sample_dir}")

    discovered: dict[int, ParentSource] = {}
    pattern = f"critical_beta*_L{length}_chain*.npz"
    for path in sorted(sample_dir.glob(pattern)):
        with np.load(path, allow_pickle=False) as npz:
            beta = float(_read_scalar(npz, "beta"))
        if not np.isclose(beta, critical_beta, rtol=0.0, atol=5e-8):
            raise ValueError(
                f"{path} is labelled critical but beta={beta:.12g}, "
                f"expected {critical_beta:.12g}"
            )
        provisional = inspect_parent_source(
            path,
            source_run=source_run,
            split="unassigned",
        )
        split = split_by_chain.get(provisional.chain)
        if split is None:
            continue
        if provisional.chain in discovered:
            raise ValueError(
                f"multiple {source_run} files found for chain {provisional.chain}"
            )
        discovered[provisional.chain] = ParentSource(
            source_run=provisional.source_run,
            path=provisional.path,
            split=split,
            chain=provisional.chain,
            seed=provisional.seed,
            n_samples=provisional.n_samples,
            length=provisional.length,
        )

    missing = sorted(set(split_by_chain).difference(discovered))
    if missing:
        raise FileNotFoundError(
            f"{source_run} is missing critical L={length} chains {missing}"
        )
    return [discovered[chain] for chain in sorted(discovered)]


def discover_default_sources(
    project_root: str | Path,
    *,
    length: int = 512,
    critical_beta: float = DEFAULT_CRITICAL_BETA,
) -> dict[str, list[ParentSource]]:
    """Discover the preregistered Stage 1 chain-level train/val/test split.

    - train: ``stage0_local`` critical chains 0--2
    - val: ``stage0_local`` critical chain 3
    - test: ``stage0_l512_extension`` critical chains 0--3
    """
    root = Path(project_root).resolve()
    sources = _discover_run(
        root,
        source_run="stage0_local",
        split_by_chain={0: "train", 1: "train", 2: "train", 3: "val"},
        length=length,
        critical_beta=critical_beta,
    )
    sources.extend(
        _discover_run(
            root,
            source_run="stage0_l512_extension",
            split_by_chain={0: "test", 1: "test", 2: "test", 3: "test"},
            length=length,
            critical_beta=critical_beta,
        )
    )
    result = {
        split: [source for source in sources if source.split == split]
        for split in ("train", "val", "test")
    }
    assert_disjoint_splits(result)
    return result


def discover_configured_sources(
    project_root: str | Path,
    source_spec: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    length: int = 512,
    critical_beta: float = DEFAULT_CRITICAL_BETA,
) -> dict[str, list[ParentSource]]:
    """Discover an explicit chain-level train/val/test source specification.

    Each split contains one or more entries of the form
    ``{"source_run": "run_name", "chains": [0, 1, ...]}``.  Complete chain
    files are assigned to exactly one split before any parent frame or crop is
    selected.  The legacy :func:`discover_default_sources` remains available for
    configs that omit an explicit source specification.
    """

    required_splits = ("train", "val", "test")
    missing_splits = [split for split in required_splits if split not in source_spec]
    extra_splits = sorted(set(source_spec).difference(required_splits))
    if missing_splits or extra_splits:
        raise ValueError(
            "source specification must contain exactly train/val/test; "
            f"missing={missing_splits}, extra={extra_splits}"
        )

    root = Path(project_root).resolve()
    result: dict[str, list[ParentSource]] = {split: [] for split in required_splits}
    assigned_run_chains: set[tuple[str, int]] = set()
    for split in required_splits:
        entries = source_spec[split]
        if not entries:
            raise ValueError(f"source specification for {split!r} must be non-empty")
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ValueError(f"source entry for {split!r} must be an object")
            source_run_value = entry.get("source_run")
            chains_value = entry.get("chains")
            if not isinstance(source_run_value, str) or not source_run_value:
                raise ValueError("each source entry requires a non-empty source_run")
            if (
                not isinstance(chains_value, Sequence)
                or isinstance(chains_value, (str, bytes))
                or not chains_value
            ):
                raise ValueError("each source entry requires a non-empty chains list")
            chains = [int(chain) for chain in chains_value]
            if any(chain < 0 for chain in chains) or len(set(chains)) != len(chains):
                raise ValueError("source chains must be unique non-negative integers")
            for chain in chains:
                key = (source_run_value, chain)
                if key in assigned_run_chains:
                    raise ValueError(
                        f"source run/chain {key!r} is assigned more than once"
                    )
                assigned_run_chains.add(key)
            result[split].extend(
                _discover_run(
                    root,
                    source_run=source_run_value,
                    split_by_chain={chain: split for chain in chains},
                    length=length,
                    critical_beta=critical_beta,
                )
            )

    assert_disjoint_splits(result)
    return result


def spins_to_tokens(spins: np.ndarray) -> np.ndarray:
    """Map Ising spins ``-1/+1`` to model tokens ``0/1``."""
    values = np.asarray(spins)
    if not np.all((values == -1) | (values == 1)):
        raise ValueError("spins must contain only -1 and +1")
    return ((values.astype(np.int16) + 1) // 2).astype(np.uint8)


def tokens_to_spins(tokens: np.ndarray) -> np.ndarray:
    """Map model tokens ``0/1`` back to Ising spins ``-1/+1``."""
    values = np.asarray(tokens)
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("tokens must contain only 0 and 1")
    return (2 * values.astype(np.int8) - 1).astype(np.int8)


def apply_d4(array: np.ndarray, transform: int) -> np.ndarray:
    """Apply one of the eight square symmetries on the final two axes.

    Indices 0--3 are counter-clockwise rotations.  Indices 4--7 first reflect
    left-to-right and then apply the corresponding rotation.
    """
    if transform < 0 or transform > 7:
        raise ValueError("transform must be an integer in [0, 7]")
    result = np.asarray(array)
    if transform >= 4:
        result = np.flip(result, axis=-1)
    result = np.rot90(result, k=transform % 4, axes=(-2, -1))
    return np.ascontiguousarray(result)


class ParentPool:
    """Seeded crop sampler with optional nested parent-frame restriction."""

    def __init__(
        self,
        sources: Sequence[ParentSource],
        *,
        seed: int,
        augment_d4: bool = False,
        global_spin_flip: bool = False,
        parent_limit: int | None = None,
        parent_subset_seed: int | None = None,
    ) -> None:
        if not sources:
            raise ValueError("sources must be non-empty")
        self.sources = tuple(sources)
        splits = {source.split for source in self.sources}
        if len(splits) != 1:
            raise ValueError("one ParentPool cannot mix train/val/test sources")
        assert_disjoint_splits({next(iter(splits)): self.sources})
        self.rng = np.random.default_rng(seed)
        self.augment_d4 = bool(augment_d4)
        self.global_spin_flip = bool(global_spin_flip)
        self._cache: dict[Path, np.ndarray] = {}
        capacities = [source.n_samples for source in self.sources]
        total_available = sum(capacities)
        if parent_limit is None:
            target = total_available
        else:
            target = int(parent_limit)
            if target < 1 or target > total_available:
                raise ValueError(
                    "parent_limit must lie between one and the total available "
                    f"parent count ({total_available})"
                )
        counts = _balanced_counts(capacities, target)
        subset_seed = seed if parent_subset_seed is None else int(parent_subset_seed)
        self.parent_limit = target
        self.parent_subset_seed = subset_seed
        self._parent_indices: dict[Path, np.ndarray] = {}
        for source, count in zip(self.sources, counts, strict=True):
            source_rng = np.random.default_rng(
                np.random.SeedSequence(
                    [subset_seed, int(source.seed), int(source.chain)]
                )
            )
            permutation = source_rng.permutation(source.n_samples)
            self._parent_indices[source.path] = np.sort(
                permutation[:count].astype(np.int64, copy=False)
            )

    @property
    def loaded_source_keys(self) -> tuple[str, ...]:
        return tuple(
            source.source_key
            for source in self.sources
            if source.path in self._cache
        )

    @property
    def selected_parent_count(self) -> int:
        """Number of parent frames eligible for sampling from this pool."""

        return int(sum(len(indices) for indices in self._parent_indices.values()))

    @property
    def selected_parent_indices(self) -> dict[str, tuple[int, ...]]:
        """Return an auditable copy of selected indices keyed by source identity."""

        return {
            source.source_key: tuple(
                int(value) for value in self._parent_indices[source.path]
            )
            for source in self.sources
        }

    def clear_cache(self) -> None:
        self._cache.clear()

    def _load(self, source: ParentSource) -> np.ndarray:
        cached = self._cache.get(source.path)
        if cached is not None:
            return cached
        with np.load(source.path, allow_pickle=False) as npz:
            missing = REQUIRED_PARENT_KEYS.difference(npz.files)
            if missing:
                raise ValueError(f"{source.path} is missing keys: {sorted(missing)}")
            spins = np.array(npz["spins"], dtype=np.int8, copy=True)
            length = int(_read_scalar(npz, "length"))
            chain = int(_read_scalar(npz, "chain"))
            seed = int(_read_scalar(npz, "seed"))
        expected_shape = (source.n_samples, source.length, source.length)
        if spins.shape != expected_shape:
            raise ValueError(
                f"{source.path} spins shape changed: {spins.shape} != {expected_shape}"
            )
        if (length, chain, seed) != (source.length, source.chain, source.seed):
            raise ValueError(f"{source.path} metadata changed after discovery")
        if not np.all((spins == -1) | (spins == 1)):
            raise ValueError(f"{source.path} spins must contain only -1 and +1")
        self._cache[source.path] = spins
        return spins

    def _make_crop(
        self,
        source: ParentSource,
        parent_index: int,
        crop_size: int,
        rng: np.random.Generator,
        *,
        augment_d4: bool,
        global_spin_flip: bool,
    ) -> tuple[np.ndarray, int, int, int, bool]:
        if crop_size < 1 or crop_size > source.length:
            raise ValueError(
                f"crop_size={crop_size} does not fit parent length={source.length}"
            )
        maximum_start = source.length - crop_size
        top = int(rng.integers(0, maximum_start + 1))
        left = int(rng.integers(0, maximum_start + 1))
        crop = self._load(source)[
            parent_index,
            top : top + crop_size,
            left : left + crop_size,
        ].copy()
        transform = int(rng.integers(0, 8)) if augment_d4 else 0
        if transform:
            crop = apply_d4(crop, transform)
        flipped = bool(rng.integers(0, 2)) if global_spin_flip else False
        if flipped:
            crop = -crop
        return crop, top, left, transform, flipped

    @staticmethod
    def _assemble(
        records: list[
            tuple[ParentSource, int, np.ndarray, int, int, int, bool]
        ],
        crop_size: int,
    ) -> CropBatch:
        tokens = np.stack(
            [spins_to_tokens(record[2]) for record in records],
            axis=0,
        )
        return CropBatch(
            tokens=tokens,
            source_keys=tuple(record[0].source_key for record in records),
            split_keys=tuple(record[0].split_key for record in records),
            parent_indices=np.asarray(
                [record[1] for record in records],
                dtype=np.int64,
            ),
            top=np.asarray([record[3] for record in records], dtype=np.int64),
            left=np.asarray([record[4] for record in records], dtype=np.int64),
            d4_index=np.asarray([record[5] for record in records], dtype=np.uint8),
            spin_flipped=np.asarray(
                [record[6] for record in records],
                dtype=np.bool_,
            ),
            crop_size=crop_size,
        )

    def sample_batch(
        self,
        *,
        batch_size: int,
        crop_size: int,
    ) -> CropBatch:
        """Sample a microbatch at exactly one spatial size."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        eligible = [
            source
            for source in self.sources
            if source.length >= crop_size and len(self._parent_indices[source.path]) > 0
        ]
        if not eligible:
            raise ValueError(f"no parent source can provide crop_size={crop_size}")

        records = []
        source_indices = self.rng.integers(0, len(eligible), size=batch_size)
        for source_index in source_indices:
            source = eligible[int(source_index)]
            allowed = self._parent_indices[source.path]
            parent_index = int(allowed[int(self.rng.integers(0, len(allowed)))])
            crop, top, left, transform, flipped = self._make_crop(
                source,
                parent_index,
                crop_size,
                self.rng,
                augment_d4=self.augment_d4,
                global_spin_flip=self.global_spin_flip,
            )
            records.append(
                (source, parent_index, crop, top, left, transform, flipped)
            )
        return self._assemble(records, crop_size)

    def fixed_evaluation_crops(
        self,
        *,
        crop_size: int,
        seed: int,
        max_parents: int | None = None,
        augment_d4: bool = False,
        global_spin_flip: bool = False,
    ) -> CropBatch:
        """Draw one fixed crop per selected parent, balanced over source chains."""
        if crop_size < 1:
            raise ValueError("crop_size must be positive")
        if any(source.length < crop_size for source in self.sources):
            raise ValueError("crop_size must fit every evaluation source")
        if max_parents is not None and max_parents < 1:
            raise ValueError("max_parents must be positive when provided")

        capacities = [len(self._parent_indices[source.path]) for source in self.sources]
        total_available = sum(capacities)
        target = total_available if max_parents is None else min(
            int(max_parents), total_available
        )
        counts = _balanced_counts(capacities, target)
        rng = np.random.default_rng(seed)
        records = []
        for source, count in zip(self.sources, counts, strict=True):
            if count == 0:
                continue
            allowed = self._parent_indices[source.path]
            parent_indices = np.sort(
                rng.choice(allowed, size=count, replace=False)
            )
            for parent_index_value in parent_indices:
                parent_index = int(parent_index_value)
                crop, top, left, transform, flipped = self._make_crop(
                    source,
                    parent_index,
                    crop_size,
                    rng,
                    augment_d4=augment_d4,
                    global_spin_flip=global_spin_flip,
                )
                records.append(
                    (source, parent_index, crop, top, left, transform, flipped)
                )
        return self._assemble(records, crop_size)


def _balanced_counts(capacities: Sequence[int], target: int) -> list[int]:
    """Round-robin allocation, so counts differ by at most one when feasible."""
    if target < 0 or target > sum(capacities):
        raise ValueError("target must lie between zero and total capacity")
    counts = [0] * len(capacities)
    remaining = target
    while remaining:
        progressed = False
        for index, capacity in enumerate(capacities):
            if counts[index] < capacity:
                counts[index] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("balanced allocation could not reach target")
    return counts


def fixed_evaluation_crops(
    sources: Sequence[ParentSource],
    *,
    crop_size: int,
    seed: int,
    max_parents: int | None = None,
) -> CropBatch:
    """Convenience wrapper for fixed, non-augmented evaluation crops."""
    pool = ParentPool(sources, seed=seed)
    return pool.fixed_evaluation_crops(
        crop_size=crop_size,
        seed=seed,
        max_parents=max_parents,
    )
