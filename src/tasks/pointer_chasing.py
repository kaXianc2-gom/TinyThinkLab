"""Multi-step symbolic state tracking (pointer chasing) task generator.

Why this task is an ideal Stage 1-4 testbed:
1. Anti-memorization: each sample has a freshly sampled transition table f: {0..V-1} -> {0..V-1}.
   Even for V=8, there are 8^8 = 16,777,216 distinct tables, so train/test graphs do not overlap.
2. Tests genuine multi-step thinking: we train on short chains (e.g. 1..4 hops) and evaluate
   out-of-distribution (OOD) on longer chains (e.g. 5..10 hops).
3. Transparent intermediate states: every intermediate state s_1, s_2, ..., s_n is known,
   allowing white-box probing without leaking intermediate labels during training.
4. Extensible rule modes for Stage 4 circuit-guided fine-tuning:
   - mode 0 (standard):  s_{t} = f(s_{t-1})
   - mode 1 (shifted):   s_{t} = (f(s_{t-1}) + 1) mod V
   - mode 2 (parity):    s_{t} = f(s_{t-1}) if s_{t-1} is even else (f(s_{t-1}) + 1) mod V
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


RULE_MODE_STANDARD = 0
RULE_MODE_SHIFTED = 1
RULE_MODE_PARITY = 2


def apply_rule_step(table: np.ndarray, state: int, mode: int, num_nodes: int) -> int:
    """Apply a single symbolic transition step under the specified rule mode."""
    nxt = int(table[state])
    if mode == RULE_MODE_STANDARD:
        return nxt
    if mode == RULE_MODE_SHIFTED:
        return (nxt + 1) % num_nodes
    if mode == RULE_MODE_PARITY:
        return nxt if (state % 2 == 0) else (nxt + 1) % num_nodes
    raise ValueError(f"Unsupported rule mode: {mode}")


def compute_trajectory(
    table: np.ndarray,
    start_node: int,
    num_hops: int,
    mode: int = RULE_MODE_STANDARD,
) -> list[int]:
    """Return [s_0, s_1, ..., s_{num_hops}] for a single transition table."""
    num_nodes = len(table)
    states = [int(start_node)]
    cur = int(start_node)
    for _ in range(num_hops):
        cur = apply_rule_step(table, cur, mode=mode, num_nodes=num_nodes)
        states.append(cur)
    return states


def _table_signature(table: np.ndarray) -> tuple[int, ...]:
    return tuple(int(x) for x in table.tolist())


@dataclass(frozen=True)
class PointerChasingSample:
    """One symbolic pointer-chasing problem instance."""

    table: np.ndarray        # shape [V], values in 0..V-1
    start_node: int          # s_0 in 0..V-1
    num_hops: int            # n >= 1
    mode: int                # rule mode id
    target: int              # s_n
    trajectory: tuple[int, ...]  # (s_0, s_1, ..., s_n), for white-box analysis only


class PointerChasingDataset(Dataset):
    """Dataset of symbolic pointer-chasing tasks with guaranteed graph disjointness option."""

    def __init__(
        self,
        num_samples: int,
        num_nodes: int = 8,
        hop_choices: Sequence[int] = (1, 2, 3, 4),
        mode: int = RULE_MODE_STANDARD,
        seed: int = 42,
        exclude_tables: set[tuple[int, ...]] | None = None,
        prefer_permutations: bool = False,
    ) -> None:
        if num_nodes < 2:
            raise ValueError("num_nodes must be >= 2")
        if not hop_choices or min(hop_choices) < 1:
            raise ValueError("hop_choices must contain positive integers")

        self.num_nodes = num_nodes
        self.hop_choices = tuple(int(h) for h in hop_choices)
        self.mode = int(mode)
        self.seed = int(seed)
        self.max_hops = max(self.hop_choices)

        rng = np.random.default_rng(seed)
        excluded = exclude_tables if exclude_tables is not None else set()

        tables: list[np.ndarray] = []
        starts: list[int] = []
        hops: list[int] = []
        targets: list[int] = []
        trajectories: list[list[int]] = []
        self.table_signatures: set[tuple[int, ...]] = set()

        attempts = 0
        max_attempts = max(num_samples * 20, 1000)
        while len(tables) < num_samples:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Unable to sample {num_samples} non-excluded tables after {max_attempts} attempts."
                )

            if prefer_permutations:
                table = rng.permutation(num_nodes).astype(np.int64)
            else:
                table = rng.integers(0, num_nodes, size=num_nodes, dtype=np.int64)

            sig = _table_signature(table)
            if sig in excluded:
                continue

            start_node = int(rng.integers(0, num_nodes))
            num_hops = int(self.hop_choices[int(rng.integers(0, len(self.hop_choices)))])
            traj = compute_trajectory(table, start_node, num_hops, mode=self.mode)

            tables.append(table)
            starts.append(start_node)
            hops.append(num_hops)
            targets.append(traj[-1])
            # Pad trajectory to max_hops + 1 with -1 for easy batching
            padded_traj = traj + [-1] * (self.max_hops + 1 - len(traj))
            trajectories.append(padded_traj)
            self.table_signatures.add(sig)

        self.tables = torch.tensor(np.stack(tables, axis=0), dtype=torch.long)
        self.starts = torch.tensor(starts, dtype=torch.long)
        self.hops = torch.tensor(hops, dtype=torch.long)
        self.modes = torch.full((num_samples,), self.mode, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.trajectories = torch.tensor(trajectories, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.tables.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "table": self.tables[idx],             # [V]
            "start": self.starts[idx],             # []
            "hops": self.hops[idx],                # []
            "mode": self.modes[idx],               # []
            "target": self.targets[idx],           # []
            "trajectory": self.trajectories[idx],  # [max_hops + 1], -1 padded
        }


def build_disjoint_splits(
    num_nodes: int = 8,
    train_size: int = 8000,
    val_size: int = 1000,
    ood_size: int = 1000,
    train_hops: Iterable[int] = (1, 2, 3, 4),
    ood_hops: Iterable[int] = (5, 6, 7, 8),
    mode: int = RULE_MODE_STANDARD,
    seed: int = 42,
    prefer_permutations: bool = False,
) -> tuple[PointerChasingDataset, PointerChasingDataset, PointerChasingDataset]:
    """Create train, in-distribution val, and longer-horizon OOD datasets with disjoint graphs."""
    train_ds = PointerChasingDataset(
        num_samples=train_size,
        num_nodes=num_nodes,
        hop_choices=tuple(train_hops),
        mode=mode,
        seed=seed,
        prefer_permutations=prefer_permutations,
    )
    used = set(train_ds.table_signatures)

    val_ds = PointerChasingDataset(
        num_samples=val_size,
        num_nodes=num_nodes,
        hop_choices=tuple(train_hops),
        mode=mode,
        seed=seed + 1000,
        exclude_tables=used,
        prefer_permutations=prefer_permutations,
    )
    used |= val_ds.table_signatures

    ood_ds = PointerChasingDataset(
        num_samples=ood_size,
        num_nodes=num_nodes,
        hop_choices=tuple(ood_hops),
        mode=mode,
        seed=seed + 2000,
        exclude_tables=used,
        prefer_permutations=prefer_permutations,
    )
    return train_ds, val_ds, ood_ds
