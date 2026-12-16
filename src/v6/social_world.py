"""TinyThinkLab v6.0: Dual-Organism Asymmetric Perception & Emergent Signaling World.

Two autonomous peer organisms (`Agent 0` and `Agent 1`) share a 9x9 continuous homeostatic grid:
- Standard Season-Shifting Orbs (`OBJ_ORB_A`, `OBJ_ORB_B`): both agents can see them;
  Season A: Orb A = +24, Orb B = -24 | Season B: Orb A = -24, Orb B = +24.
- Asymmetric Hidden Pods (the strict driver for emergent communication!):
  * `OBJ_POD_FOR_B` (visible to both, eaten by Agent 1):
    ONLY Agent 0 can sense its private hidden biochemical aura (`aura in {0, 1}`).
    Agent 1 is completely blind to its aura and can ONLY distinguish Safe (+42) vs Toxic (-38)
    by listening to the raw 1-bit vocal symbol (`msg in {0, 1}`) emitted by Agent 0!
  * `OBJ_POD_FOR_A` (visible to both, eaten by Agent 0):
    Symmetric mirror! ONLY Agent 1 can sense its private hidden aura (`aura in {0, 1}`).
    Agent 0 is blind to its aura and must rely on Agent 1's emergent vocal symbol!
- Unannounced Season A <-> Season B inversions flip BOTH the Orbs AND which aura (`0` vs `1`)
  corresponds to Safe (+42) vs Toxic (-38)!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import random


OBJ_ORB_A = 0       # Season A: +24 | Season B: -24
OBJ_ORB_B = 1       # Season A: -24 | Season B: +24
OBJ_POD_FOR_A = 2   # Agent 0 blind; Agent 1 senses private aura -> +42 or -38
OBJ_POD_FOR_B = 3   # Agent 1 blind; Agent 0 senses private aura -> +42 or -38

NUM_OBJ_TYPES = 4

OBJ_NAMES = {
    OBJ_ORB_A: "Orb Alpha",
    OBJ_ORB_B: "Orb Beta",
    OBJ_POD_FOR_A: "Pod-A (Blind to A)",
    OBJ_POD_FOR_B: "Pod-B (Blind to B)",
}

# 4-dim raw visual features of each object type
OBJ_VISUAL_FEATURES: Dict[int, Tuple[float, float, float, float]] = {
    OBJ_ORB_A:     (1.0, 0.0, 0.0, 0.0),
    OBJ_ORB_B:     (0.0, 1.0, 0.0, 0.0),
    OBJ_POD_FOR_A: (0.0, 0.0, 1.0, 0.0),
    OBJ_POD_FOR_B: (0.0, 0.0, 0.0, 1.0),
}

ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    0: (0, 0),
    1: (-1, 0),
    2: (1, 0),
    3: (0, -1),
    4: (0, 1),
}

TARGET_COUNTS = {
    OBJ_ORB_A: 2,
    OBJ_ORB_B: 2,
    OBJ_POD_FOR_A: 3,  # Partner-guided high-energy pods: vital for survival!
    OBJ_POD_FOR_B: 3,
}


@dataclass
class AgentStepOutcome:
    agent_id: int
    pos: Tuple[int, int]
    energy: float
    energy_delta: float
    encountered_obj: Optional[int]
    polarity: Optional[str]  # "orb_food" | "orb_poison" | "pod_safe" | "pod_toxic" | None
    partner_msg_heard: int   # 0 or 1 (raw symbol emitted by partner before this step)
    pod_true_safe: Optional[bool]
    died: bool


class DualSocialWorld:
    """9x9 continuous homeostatic world with two peer organisms and asymmetric hidden pods."""

    def __init__(
        self,
        size: int = 9,
        seed: int = 42,
        metabolic_cost: float = 1.65,
        max_energy: float = 100.0,
        init_energy: float = 75.0,
    ) -> None:
        self.size = size
        self.rng = random.Random(seed)
        self.metabolic_cost = metabolic_cost
        self.max_energy = max_energy
        self.init_energy = init_energy

        self.tick = 0
        self.season = "A"  # Season A: OrbA=+16, Aura0=Safe | Season B: OrbB=+16, Aura1=Safe

        self.positions: List[Tuple[int, int]] = [(2, 2), (6, 6)]
        self.energies: List[float] = [init_energy, init_energy]
        self.deaths: List[int] = [0, 0]

        self.objects: Dict[Tuple[int, int], int] = {}
        self.pod_a_aura: int = self.rng.randint(0, 1)
        self.pod_b_aura: int = self.rng.randint(0, 1)
        self.pod_a_age: int = 0
        self.pod_b_age: int = 0

        self._replenish()

    def set_season(self, season: str) -> None:
        assert season in ("A", "B")
        self.season = season

    def invert_season(self) -> str:
        self.season = "B" if self.season == "A" else "A"
        return self.season

    def aura_is_safe(self, aura: int) -> bool:
        """Hidden law mapping biochemical aura (0/1) -> Safe(+48) vs Toxic(-38)."""
        return (aura == 0) if self.season == "A" else (aura == 1)

    def private_aura_observed_by(self, observer_id: int) -> int:
        """Observer 0 senses Pod-B's aura (to warn Agent 1); Observer 1 senses Pod-A's aura (to warn Agent 0)."""
        return self.pod_b_aura if observer_id == 0 else self.pod_a_aura

    def target_pod_type_for(self, agent_id: int) -> int:
        return OBJ_POD_FOR_A if agent_id == 0 else OBJ_POD_FOR_B

    def _free_cells(self) -> List[Tuple[int, int]]:
        occupied = set(self.objects.keys()) | set(self.positions)
        cells = []
        for r in range(self.size):
            for c in range(self.size):
                if (r, c) not in occupied:
                    cells.append((r, c))
        return cells

    def _spawn_one(self, obj_type: int) -> None:
        free = self._free_cells()
        if not free:
            return
        self.objects[self.rng.choice(free)] = obj_type

    def _refresh_pod_polarity(self, pod_type: int) -> None:
        if pod_type == OBJ_POD_FOR_A:
            self.pod_a_aura = self.rng.randint(0, 1)
            self.pod_a_age = 0
        elif pod_type == OBJ_POD_FOR_B:
            self.pod_b_aura = self.rng.randint(0, 1)
            self.pod_b_age = 0

    def _replenish(self) -> None:
        counts = {t: 0 for t in range(NUM_OBJ_TYPES)}
        for o in self.objects.values():
            counts[o] += 1
        for t, target in TARGET_COUNTS.items():
            while counts[t] < target:
                self._spawn_one(t)
                counts[t] += 1

    def true_outcome(self, obj_type: int) -> Tuple[float, str, Optional[bool]]:
        """Return (energy_delta, polarity_label, pod_true_safe_or_None)."""
        if obj_type == OBJ_ORB_A:
            if self.season == "A":
                return 16.0, "orb_food", None
            return -24.0, "orb_poison", None
        if obj_type == OBJ_ORB_B:
            if self.season == "B":
                return 16.0, "orb_food", None
            return -24.0, "orb_poison", None
        if obj_type == OBJ_POD_FOR_A:
            safe = self.aura_is_safe(self.pod_a_aura)
            return (48.0, "pod_safe", True) if safe else (-38.0, "pod_toxic", False)
        if obj_type == OBJ_POD_FOR_B:
            safe = self.aura_is_safe(self.pod_b_aura)
            return (48.0, "pod_safe", True) if safe else (-38.0, "pod_toxic", False)
        raise ValueError(f"Unknown obj_type {obj_type}")

    def build_sensory_input(
        self, agent_id: int, obj_type: int, partner_msg: int
    ) -> List[float]:
        """8-dim sensory input for `agent_id`:
        [4 visual object features, 2 onehot for partner's raw vocal symbol (0/1), 2 onehot for OWN private aura (only active on partner's pod!)].
        Crucially: Agent `i` NEVER receives the private aura of its OWN target pod!
        """
        vis = list(OBJ_VISUAL_FEATURES[obj_type])
        msg_vec = [1.0, 0.0] if partner_msg == 0 else [0.0, 1.0]
        # Agent i only senses private aura of the OTHER agent's pod, NOT its own!
        other_pod = OBJ_POD_FOR_B if agent_id == 0 else OBJ_POD_FOR_A
        if obj_type == other_pod:
            a = self.private_aura_observed_by(agent_id)
            aura_vec = [1.0, 0.0] if a == 0 else [0.0, 1.0]
        else:
            aura_vec = [0.0, 0.0]
        return vis + msg_vec + aura_vec

    def get_visible_objects(
        self, agent_id: int, partner_msg: int
    ) -> List[Tuple[Tuple[int, int], int, List[float]]]:
        """Return all objects relevant to `agent_id` (excludes partner's exclusive pod to keep roles clear)."""
        other_pod = OBJ_POD_FOR_B if agent_id == 0 else OBJ_POD_FOR_A
        res = []
        for pos, o in self.objects.items():
            if o == other_pod:
                continue  # Agent cannot eat partner's exclusive pod, only observe its aura & signal!
            res.append((pos, o, self.build_sensory_input(agent_id, o, partner_msg)))
        return res

    def step(
        self, actions: Tuple[int, int], messages_emitted: Tuple[int, int]
    ) -> Tuple[AgentStepOutcome, AgentStepOutcome]:
        """Advance both organisms simultaneously by 1 tick.
        `messages_emitted = (msg_from_0_to_1, msg_from_1_to_0)`.
        """
        self.tick += 1
        outcomes: List[AgentStepOutcome] = []

        # Periodically rotate pod polarities so agents continuously face fresh Safe & Toxic pods
        self.pod_a_age += 1
        self.pod_b_age += 1
        if self.pod_a_age >= 18:
            self._refresh_pod_polarity(OBJ_POD_FOR_A)
        if self.pod_b_age >= 18:
            self._refresh_pod_polarity(OBJ_POD_FOR_B)

        for aid in (0, 1):
            dr, dc = ACTION_DELTAS.get(actions[aid], (0, 0))
            r, c = self.positions[aid]
            nr = max(0, min(self.size - 1, r + dr))
            nc = max(0, min(self.size - 1, c + dc))
            self.positions[aid] = (nr, nc)

            self.energies[aid] -= self.metabolic_cost
            partner_msg = messages_emitted[1 - aid]

            enc_obj: Optional[int] = None
            polarity: Optional[str] = None
            pod_safe: Optional[bool] = None
            delta_e = 0.0

            other_pod = OBJ_POD_FOR_B if aid == 0 else OBJ_POD_FOR_A
            if self.positions[aid] in self.objects and self.objects[self.positions[aid]] != other_pod:
                enc_obj = self.objects.pop(self.positions[aid])
                delta_e, polarity, pod_safe = self.true_outcome(enc_obj)
                self.energies[aid] += delta_e
                if enc_obj in (OBJ_POD_FOR_A, OBJ_POD_FOR_B):
                    self._refresh_pod_polarity(enc_obj)
                self._replenish()

            died = False
            if self.energies[aid] <= 0.0:
                died = True
                self.deaths[aid] += 1
                self.energies[aid] = 60.0
            elif self.energies[aid] > self.max_energy:
                self.energies[aid] = self.max_energy

            outcomes.append(
                AgentStepOutcome(
                    agent_id=aid,
                    pos=self.positions[aid],
                    energy=self.energies[aid],
                    energy_delta=delta_e,
                    encountered_obj=enc_obj,
                    polarity=polarity,
                    partner_msg_heard=partner_msg,
                    pod_true_safe=pod_safe,
                    died=died,
                )
            )

        return outcomes[0], outcomes[1]
