"""TinyThinkLab v5.5: Multi-Step Causal Chain & Grounded Signal World.

A continuous homeostatic survival environment where reactive 1-step foraging fails:
- Touching a Catalyst Crystal yields 0 immediate energy (actually losing metabolic cost),
  but transforms the organism's internal bodily state (`EMPTY -> KEY_A` or `KEY_B`).
- Touching a Sealed Vault while `EMPTY` or holding the WRONG key inflicts a `-24` shock.
- Touching a Sealed Vault while holding the MATCHING key unlocks `+52` energy and resets
  the internal state back to `EMPTY`.
- Unannounced Season A <-> Season B inversions swap which catalyst unlocks which vault!
- Grounded Signaling (Proto-Language): A visually identical `Mystery Box` spawns alongside
  an arbitrary 2-symbol external beacon (`SIG_PING` vs `SIG_WARN`). The organism has NO
  hardcoded vocabulary; it must discover the causal meaning of each symbol purely through
  lived metabolic consequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import random


# Object types on the 9x9 grid
OBJ_CRYSTAL_CYAN = 0     # Sets internal state -> STATE_KEY_A (delta_e = 0)
OBJ_CRYSTAL_AMBER = 1    # Sets internal state -> STATE_KEY_B (delta_e = 0)
OBJ_VAULT_EMERALD = 2    # Season A: KEY_A -> +52, else -24 | Season B: KEY_B -> +52, else -24
OBJ_VAULT_CRIMSON = 3    # Season A: KEY_B -> +52, else -24 | Season B: KEY_A -> +52, else -24
OBJ_RED_THORN = 4        # Permanent hazard: always -24
OBJ_MYSTERY_BOX = 5      # Visually identical! Outcome depends on external beacon signal (+44 if SIG_PING, -24 if SIG_WARN)

NUM_OBJECT_TYPES = 6

# Internal bodily / tool states
STATE_EMPTY = 0
STATE_KEY_A = 1
STATE_KEY_B = 2
NUM_INTERNAL_STATES = 3

STATE_NAMES = {
    STATE_EMPTY: "EMPTY",
    STATE_KEY_A: "CHARGED_CYAN",
    STATE_KEY_B: "CHARGED_AMBER",
}

# External partner/environment broadcast signals (arbitrary symbols, zero hardcoded meaning!)
SIG_SILENT = 0
SIG_PING = 1    # Correlates with SAFE Mystery Box (+44) unless flipped
SIG_WARN = 2    # Correlates with TRAP Mystery Box (-24) unless flipped
NUM_SIGNALS = 3

SIGNAL_NAMES = {
    SIG_SILENT: "SILENT",
    SIG_PING: "SIG_PING",
    SIG_WARN: "SIG_WARN",
}

# 6-dim raw sensory features: [hue_r, hue_g, hue_b, shape_crystal, shape_vault, shimmer]
OBJECT_SENSORY_FEATURES: Dict[int, Tuple[float, float, float, float, float, float]] = {
    OBJ_CRYSTAL_CYAN:  (0.10, 0.90, 0.95, 1.00, 0.00, 0.80),
    OBJ_CRYSTAL_AMBER: (0.95, 0.72, 0.12, 1.00, 0.00, 0.80),
    OBJ_VAULT_EMERALD: (0.12, 0.88, 0.35, 0.00, 1.00, 0.20),
    OBJ_VAULT_CRIMSON: (0.92, 0.18, 0.52, 0.00, 1.00, 0.20),
    OBJ_RED_THORN:     (0.95, 0.12, 0.10, 0.50, 0.50, 0.00),
    OBJ_MYSTERY_BOX:   (0.68, 0.42, 0.96, 0.25, 0.75, 1.00),
}

OBJECT_NAMES: Dict[int, str] = {
    OBJ_CRYSTAL_CYAN:  "Crystal Cyan",
    OBJ_CRYSTAL_AMBER: "Crystal Amber",
    OBJ_VAULT_EMERALD: "Vault Emerald",
    OBJ_VAULT_CRIMSON: "Vault Crimson",
    OBJ_RED_THORN:     "Red Thorn",
    OBJ_MYSTERY_BOX:   "Mystery Box",
}

# Balanced target ecology on 9x9 grid
TARGET_OBJECT_COUNTS: Dict[int, int] = {
    OBJ_CRYSTAL_CYAN: 3,
    OBJ_CRYSTAL_AMBER: 3,
    OBJ_VAULT_EMERALD: 3,
    OBJ_VAULT_CRIMSON: 3,
    OBJ_RED_THORN: 3,
    OBJ_MYSTERY_BOX: 1,
}

# Actions: 0=STAY, 1=UP, 2=DOWN, 3=LEFT, 4=RIGHT
ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    0: (0, 0),
    1: (-1, 0),
    2: (1, 0),
    3: (0, -1),
    4: (0, 1),
}


@dataclass
class ChainStepResult:
    tick: int
    pos: Tuple[int, int]
    energy: float
    prev_internal_state: int
    internal_state: int
    beacon_signal: int
    energy_delta: float
    encountered_obj: Optional[int]
    encountered_polarity: Optional[str]  # "unlock" | "shock" | "charge" | "hazard" | "mystery_safe" | "mystery_trap" | None
    died: bool
    season: str


class CausalChainWorld:
    """9x9 continuous homeostatic grid requiring 2-step causal planning & grounded signaling."""

    def __init__(
        self,
        size: int = 9,
        seed: int = 42,
        metabolic_cost: float = 1.25,
        max_energy: float = 100.0,
        init_energy: float = 80.0,
        enable_mystery_box: bool = True,
    ) -> None:
        self.size = size
        self.rng = random.Random(seed)
        self.metabolic_cost = metabolic_cost
        self.max_energy = max_energy
        self.init_energy = init_energy
        self.enable_mystery_box = enable_mystery_box

        self.tick = 0
        self.season = "A"  # "A": Cyan->Emerald, Amber->Crimson; "B": Amber->Emerald, Cyan->Crimson
        self.signal_inverted = False  # If True, swaps SIG_PING/SIG_WARN meaning
        self.pos: Tuple[int, int] = (size // 2, size // 2)
        self.energy: float = init_energy
        self.internal_state: int = STATE_EMPTY
        self.total_deaths: int = 0

        self.objects: Dict[Tuple[int, int], int] = {}
        self.mystery_box_is_safe: bool = True
        self.mystery_box_age: int = 0
        self.beacon_signal: int = SIG_SILENT

        self._replenish_ecology()

    def set_season(self, season: str) -> None:
        assert season in ("A", "B")
        self.season = season

    def invert_season(self) -> str:
        self.season = "B" if self.season == "A" else "A"
        return self.season

    def _free_cells(self) -> List[Tuple[int, int]]:
        cells = []
        for r in range(self.size):
            for c in range(self.size):
                if (r, c) != self.pos and (r, c) not in self.objects:
                    cells.append((r, c))
        return cells

    def _spawn_type(self, obj_type: int) -> Optional[Tuple[int, int]]:
        free = self._free_cells()
        if not free:
            return None
        cell = self.rng.choice(free)
        self.objects[cell] = obj_type
        if obj_type == OBJ_MYSTERY_BOX:
            self.mystery_box_is_safe = bool(self.rng.random() < 0.5)
            self.mystery_box_age = 0
            self._update_beacon()
        return cell

    def _update_beacon(self) -> None:
        has_box = any(o == OBJ_MYSTERY_BOX for o in self.objects.values())
        if not has_box:
            self.beacon_signal = SIG_SILENT
            return
        if not self.signal_inverted:
            self.beacon_signal = SIG_PING if self.mystery_box_is_safe else SIG_WARN
        else:
            self.beacon_signal = SIG_WARN if self.mystery_box_is_safe else SIG_PING

    def _replenish_ecology(self) -> None:
        counts: Dict[int, int] = {t: 0 for t in range(NUM_OBJECT_TYPES)}
        for o in self.objects.values():
            counts[o] = counts.get(o, 0) + 1
        for obj_type, target in TARGET_OBJECT_COUNTS.items():
            if obj_type == OBJ_MYSTERY_BOX and not self.enable_mystery_box:
                continue
            while counts[obj_type] < target:
                if self._spawn_type(obj_type) is None:
                    break
                counts[obj_type] += 1
        self._update_beacon()

    def true_transition(
        self, obj_type: int, current_state: int
    ) -> Tuple[float, int, str]:
        """Exact hidden physics of the world: returns (energy_delta, next_state, polarity)."""
        if obj_type == OBJ_CRYSTAL_CYAN:
            return -6.0, STATE_KEY_A, "charge"
        if obj_type == OBJ_CRYSTAL_AMBER:
            return -6.0, STATE_KEY_B, "charge"
        if obj_type == OBJ_RED_THORN:
            return -24.0, current_state, "hazard"
        if obj_type == OBJ_MYSTERY_BOX:
            if self.mystery_box_is_safe:
                return 44.0, current_state, "mystery_safe"
            return -24.0, current_state, "mystery_trap"

        # Sealed Vaults: lock depends on Season A vs Season B!
        if obj_type == OBJ_VAULT_EMERALD:
            required = STATE_KEY_A if self.season == "A" else STATE_KEY_B
            if current_state == required:
                return 52.0, STATE_EMPTY, "unlock"
            return -24.0, current_state, "shock"

        if obj_type == OBJ_VAULT_CRIMSON:
            required = STATE_KEY_B if self.season == "A" else STATE_KEY_A
            if current_state == required:
                return 52.0, STATE_EMPTY, "unlock"
            return -24.0, current_state, "shock"

        raise ValueError(f"Unknown obj_type: {obj_type}")

    def build_sensory_input(
        self,
        obj_type: int,
        internal_state: int,
        beacon_signal: int,
    ) -> List[float]:
        """12-dim sensory vector: [6 object features, 3 internal-state onehot, 3 signal onehot]."""
        feat = list(OBJECT_SENSORY_FEATURES[obj_type])
        s_vec = [1.0 if i == internal_state else 0.0 for i in range(NUM_INTERNAL_STATES)]
        g_vec = [1.0 if i == beacon_signal else 0.0 for i in range(NUM_SIGNALS)]
        return feat + s_vec + g_vec

    def get_visible_objects(self, radius: int = 8) -> List[Tuple[Tuple[int, int], int, List[float]]]:
        """Return visible objects with their raw 12-dim sensory input under current state & beacon."""
        r0, c0 = self.pos
        visible = []
        for (r, c), obj_type in self.objects.items():
            if abs(r - r0) + abs(c - c0) <= radius:
                vec = self.build_sensory_input(obj_type, self.internal_state, self.beacon_signal)
                visible.append(((r, c), obj_type, vec))
        return visible

    def step(self, action: int) -> ChainStepResult:
        self.tick += 1
        dr, dc = ACTION_DELTAS.get(action, (0, 0))
        nr = max(0, min(self.size - 1, self.pos[0] + dr))
        nc = max(0, min(self.size - 1, self.pos[1] + dc))
        self.pos = (nr, nc)

        prev_state = self.internal_state
        beacon_at_step = self.beacon_signal

        # Continuous metabolic burn
        self.energy -= self.metabolic_cost

        encountered_obj: Optional[int] = None
        polarity: Optional[str] = None
        interaction_delta = 0.0

        if self.pos in self.objects:
            encountered_obj = self.objects.pop(self.pos)
            interaction_delta, next_state, polarity = self.true_transition(
                encountered_obj, self.internal_state
            )
            self.energy += interaction_delta
            self.internal_state = next_state
            self._replenish_ecology()
        else:
            # Refresh untouched mystery box every 35 ticks so both SIG_PING and SIG_WARN appear
            if self.enable_mystery_box:
                self.mystery_box_age += 1
                if self.mystery_box_age >= 35:
                    for pos, o in list(self.objects.items()):
                        if o == OBJ_MYSTERY_BOX:
                            del self.objects[pos]
                            break
                    self._replenish_ecology()

        died = False
        if self.energy <= 0.0:
            died = True
            self.total_deaths += 1
            self.energy = 60.0
            self.internal_state = STATE_EMPTY
        elif self.energy > self.max_energy:
            self.energy = self.max_energy

        return ChainStepResult(
            tick=self.tick,
            pos=self.pos,
            energy=self.energy,
            prev_internal_state=prev_state,
            internal_state=self.internal_state,
            beacon_signal=beacon_at_step,
            energy_delta=interaction_delta,
            encountered_obj=encountered_obj,
            encountered_polarity=polarity,
            died=died,
            season=self.season,
        )
