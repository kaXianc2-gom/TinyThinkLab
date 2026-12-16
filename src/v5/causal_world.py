"""Continuous Homeostatic Causal World for v5.0 Zero-LLM Active-Inference Experiments.

Design principles:
- Zero supervised answers or explicit rule-ID labels given to the creature.
- Real metabolic homeostasis: every tick costs energy; hitting 0 energy triggers a collapse.
- Hidden causal laws govern 4 object types (represented purely by sensory feature vectors),
  with unannounced Regime Shifts (Season A -> Season B law inversion -> Season A return).
- Supports introducing a never-before-seen Novel Object (Type 4) to test epistemic uncertainty
  ("knowing what it doesn't know") and state-dependent curiosity vs risk aversion.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# 5 actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=STAY
ACTIONS: List[Tuple[int, int]] = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
ACTION_NAMES: List[str] = ["上", "下", "左", "右", "停"]

# Object IDs: 0=empty, 1..4=regular sensory objects, 5=novel mystery object
EMPTY = 0
OBJ_RED_CIRCLE = 1
OBJ_BLUE_SQUARE = 2
OBJ_GREEN_TRIANGLE = 3
OBJ_YELLOW_DIAMOND = 4
OBJ_PURPLE_STAR = 5  # Novel object introduced mid-life

OBJECT_NAMES: Dict[int, str] = {
    EMPTY: "空地",
    OBJ_RED_CIRCLE: "红圆果",
    OBJ_BLUE_SQUARE: "蓝方晶",
    OBJ_GREEN_TRIANGLE: "绿三角",
    OBJ_YELLOW_DIAMOND: "黄菱刺",
    OBJ_PURPLE_STAR: "紫星体(未知)",
}

# Pure sensory feature vectors (6-dim: color/shape/pulse cues; ZERO reward label inside!)
OBJECT_SENSORY_FEATURES: Dict[int, List[float]] = {
    EMPTY: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    OBJ_RED_CIRCLE: [1.0, 0.0, 0.0, 0.0, 1.0, 0.2],
    OBJ_BLUE_SQUARE: [0.0, 1.0, 0.0, 0.0, 0.0, 0.8],
    OBJ_GREEN_TRIANGLE: [0.0, 0.0, 1.0, 0.0, 0.8, 0.1],
    OBJ_YELLOW_DIAMOND: [0.0, 0.0, 0.0, 1.0, 0.2, 0.9],
    OBJ_PURPLE_STAR: [0.7, 0.7, 0.0, 0.7, 0.5, 0.5],  # Distinct novel sensory signature
}

# Hidden World Laws (NEVER exposed to the creature!)
WORLD_LAWS: Dict[int, Dict[int, float]] = {
    # Season A: Red & Green nourish (+26/+30), Blue & Yellow poison (-28/-32)
    0: {
        OBJ_RED_CIRCLE: 26.0,
        OBJ_BLUE_SQUARE: -28.0,
        OBJ_GREEN_TRIANGLE: 30.0,
        OBJ_YELLOW_DIAMOND: -32.0,
        OBJ_PURPLE_STAR: 24.0,  # Actually nourishing once discovered!
    },
    # Season B (Full Law Inversion!): Blue & Yellow nourish, Red & Green poison!
    1: {
        OBJ_RED_CIRCLE: -28.0,
        OBJ_BLUE_SQUARE: 26.0,
        OBJ_GREEN_TRIANGLE: -32.0,
        OBJ_YELLOW_DIAMOND: 30.0,
        OBJ_PURPLE_STAR: -24.0,
    },
}


@dataclass
class StepOutcome:
    tick: int
    law_id: int  # Ground truth for evaluation ONLY — NEVER fed to creature!
    action: int
    pos: Tuple[int, int]
    encountered_obj: int
    sensory_vec: List[float]
    energy_delta: float
    energy_after: float
    died: bool


class HomeostaticCausalWorld:
    """9x9 continuous survival grid with unannounced causal law shifts."""

    def __init__(
        self,
        size: int = 9,
        num_objects: int = 20,
        metabolic_cost: float = 1.4,
        max_energy: float = 100.0,
        seed: int = 42,
    ) -> None:
        self.size = size
        self.num_objects = num_objects
        self.metabolic_cost = metabolic_cost
        self.max_energy = max_energy
        self.rng = random.Random(seed)

        self.grid = np.zeros((size, size), dtype=np.int32)
        self.pos = (size // 2, size // 2)
        self.energy = 75.0
        self.tick = 0
        self.law_id = 0
        self.allow_novel = False
        self.deaths = 0
        self._populate()

    def set_law(self, law_id: int) -> None:
        if law_id not in WORLD_LAWS:
            raise ValueError(f"Unknown law_id: {law_id}")
        self.law_id = law_id

    def enable_novel_object(self, enabled: bool = True) -> None:
        self.allow_novel = enabled
        if enabled:
            # Spawn 2 novel objects at empty cells
            for _ in range(2):
                self._spawn_one(OBJ_PURPLE_STAR)

    def _empty_cells(self) -> List[Tuple[int, int]]:
        cells = []
        for r in range(self.size):
            for c in range(self.size):
                if (r, c) != self.pos and self.grid[r, c] == EMPTY:
                    cells.append((r, c))
        return cells

    def _spawn_one(self, obj_type: Optional[int] = None) -> None:
        empties = self._empty_cells()
        if not empties:
            return
        r, c = self.rng.choice(empties)
        if obj_type is None:
            base_pool = [OBJ_RED_CIRCLE, OBJ_BLUE_SQUARE, OBJ_GREEN_TRIANGLE, OBJ_YELLOW_DIAMOND]
            if self.allow_novel and int((self.grid == OBJ_PURPLE_STAR).sum()) < 2 and self.rng.random() < 0.25:
                obj_type = OBJ_PURPLE_STAR
            else:
                # Ecological replenishment: replenish the scarcest base types so the world stays balanced
                counts = {t: int((self.grid == t).sum()) for t in base_pool}
                min_c = min(counts.values())
                scarcest = [t for t, cnt in counts.items() if cnt == min_c]
                obj_type = self.rng.choice(scarcest)
        self.grid[r, c] = obj_type

    def _populate(self) -> None:
        self.grid.fill(EMPTY)
        # Balanced initial objects across the 4 base types
        base_types = [OBJ_RED_CIRCLE, OBJ_BLUE_SQUARE, OBJ_GREEN_TRIANGLE, OBJ_YELLOW_DIAMOND]
        for i in range(self.num_objects):
            self._spawn_one(base_types[i % len(base_types)])

    def peek_action_sensory(self, action: int) -> Tuple[Tuple[int, int], int, List[float]]:
        """Return (next_pos, obj_id, sensory_vec) visible right along candidate action direction.

        Mimics biological vision/olfaction: the creature can SEE the sensory features of the
        adjacent tile before stepping on it, WITHOUT knowing its hidden causal effect!
        """
        dr, dc = ACTIONS[action]
        nr = (self.pos[0] + dr) % self.size
        nc = (self.pos[1] + dc) % self.size
        obj_id = int(self.grid[nr, nc])
        return (nr, nc), obj_id, list(OBJECT_SENSORY_FEATURES[obj_id])

    def sense_local_vision(self, radius: int = 2) -> List[Tuple[int, int, int, List[float]]]:
        """Return visible objects within Manhattan/Chebyshev radius (for 2-step imagination)."""
        r0, c0 = self.pos
        visible = []
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if dr == 0 and dc == 0:
                    continue
                nr = (r0 + dr) % self.size
                nc = (c0 + dc) % self.size
                obj = int(self.grid[nr, nc])
                if obj != EMPTY:
                    visible.append((dr, dc, obj, list(OBJECT_SENSORY_FEATURES[obj])))
        return visible

    def step(self, action: int) -> StepOutcome:
        self.tick += 1
        dr, dc = ACTIONS[action]
        nr = (self.pos[0] + dr) % self.size
        nc = (self.pos[1] + dc) % self.size
        self.pos = (nr, nc)

        obj_id = int(self.grid[nr, nc])
        sensory = list(OBJECT_SENSORY_FEATURES[obj_id])

        # Hidden causal consequence
        effect = WORLD_LAWS[self.law_id].get(obj_id, 0.0) if obj_id != EMPTY else 0.0
        if obj_id != EMPTY:
            self.grid[nr, nc] = EMPTY
            # Keep world population steady
            self._spawn_one()

        # Real metabolic homeostasis
        delta = effect - self.metabolic_cost
        self.energy = min(self.max_energy, self.energy + delta)
        died = False
        if self.energy <= 0.0:
            died = True
            self.deaths += 1
            self.energy = 60.0  # Respawn with pain shock recorded in outcome

        return StepOutcome(
            tick=self.tick,
            law_id=self.law_id,
            action=action,
            pos=self.pos,
            encountered_obj=obj_id,
            sensory_vec=sensory,
            energy_delta=effect,  # Pure object causal consequence (metabolic cost is known constant)
            energy_after=round(self.energy, 2),
            died=died,
        )

    def snapshot_grid(self) -> List[List[int]]:
        return self.grid.tolist()
