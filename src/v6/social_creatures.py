"""TinyThinkLab v6.0: Dual-Organism Emergent-Language & Disjoint-Circuit Peer Creatures.

Zero LLM, zero SFT, ZERO hardcoded vocabulary (~1,680 trainable params per organism!).
Each peer organism contains:
1. World Model Ensemble (K=3, 8 -> 48 -> 1, SiLU, fc2 bias=False, bit-exact Adam isolation):
   Predicts metabolic Delta E for visible objects given `(obj_visual, partner_raw_symbol, own_aura)`.
2. Neural Vocal Organ (2 -> 48 -> 2, SiLU, fc2 bias=False, sharing the active regime circuit gate!):
   Maps private hidden aura observation (`aura in {0, 1}`) -> raw meaningless symbol (`0` or `1`).
   Trained purely via permutation-symmetric social survival policy gradient (REINFORCE):
   - Zero bias toward `0=Safe` or `1=Safe`: different seeds spontaneously invent opposite dictionaries!
   - When Season A -> B flips, each organism spawns isolated Regime 1; on Season A return,
     recalling Regime 0 simultaneously restores BOTH its foraging laws AND its invented dictionary!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.v6.social_world import (
    ACTION_DELTAS,
    DualSocialWorld,
    OBJ_NAMES,
    OBJ_POD_FOR_A,
    OBJ_POD_FOR_B,
)


class DisjointSocialWorldHead(nn.Module):
    """8 -> 48 -> 1 world model head with strictly disjoint per-regime SiLU slices."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 48) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc1.bias)
        nn.init.uniform_(self.fc2.weight, -0.20, 0.20)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x)) * gate
        return self.fc2(h).squeeze(-1) * 40.0


class DisjointVocalOrgan(nn.Module):
    """2 -> 48 -> 2 neural vocal organ gated by the organism's active causal regime."""

    def __init__(self, in_dim: int = 2, hidden_dim: int = 48) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2, bias=False)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc1.bias)
        nn.init.uniform_(self.fc2.weight, -0.15, 0.15)

    def forward(self, aura_onehot: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(aura_onehot)) * gate
        return self.fc2(h)


@dataclass
class SocialDecision:
    action: int
    target_pos: Optional[Tuple[int, int]]
    target_obj: Optional[int]
    expected_reward: float
    epistemic_uncertainty: float
    expected_efe: float


class SocialActiveOrganism:
    """1,680-param peer organism with active-inference world model + emergent vocal organ."""

    def __init__(
        self,
        agent_id: int,
        hidden_dim: int = 48,
        ensemble_size: int = 3,
        max_regimes: int = 3,
        lr_world: float = 0.022,
        lr_vocal: float = 0.06,
        seed: int = 42,
        enable_circuit_gating: bool = True,
        enable_comms: bool = True,
    ) -> None:
        self.agent_id = agent_id
        self.hidden_dim = hidden_dim
        self.ensemble_size = ensemble_size
        self.max_regimes = max_regimes if enable_circuit_gating else 1
        self.enable_circuit_gating = enable_circuit_gating
        self.enable_comms = enable_comms
        self.rng = random.Random(seed + 101 * agent_id)
        torch.manual_seed(seed + 101 * agent_id)

        self.heads = nn.ModuleList(
            [DisjointSocialWorldHead(8, hidden_dim) for _ in range(ensemble_size)]
        )
        self.world_opts = [torch.optim.Adam(h.parameters(), lr=lr_world) for h in self.heads]

        self.vocal = DisjointVocalOrgan(2, hidden_dim)
        self.vocal_opt = torch.optim.Adam(self.vocal.parameters(), lr=lr_vocal)

        self.slice_size = hidden_dim // max_regimes if enable_circuit_gating else hidden_dim
        self.regime_gates: List[torch.Tensor] = [self._make_gate(0)]
        self.active_regime: int = 0

        self.regime_clusters: Dict[int, Dict[Tuple[int, ...], deque]] = {0: {}}
        self.regime_exp_count: Dict[int, int] = {0: 0}
        self.max_per_cluster: int = 5

        self.regime_switches: List[Dict[str, object]] = []
        self.dmn_replays: int = 0
        self.vocal_updates: int = 0
        self.last_surprise: float = 0.0
        self.last_emitted_msg: int = 0
        self.last_observed_aura: int = 0

    def _make_gate(self, rid: int) -> torch.Tensor:
        if not self.enable_circuit_gating:
            return torch.ones(self.hidden_dim)
        g = torch.zeros(self.hidden_dim)
        start = rid * self.slice_size
        end = min(self.hidden_dim, start + self.slice_size)
        g[start:end] = 1.0
        return g

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.heads.parameters()) + sum(
            p.numel() for p in self.vocal.parameters()
        )

    def _ckey(self, vec: List[float]) -> Tuple[int, ...]:
        return tuple(int(round(v * 4.0)) for v in vec)

    def _visits(self, rid: int, vec: List[float]) -> int:
        b = self.regime_clusters[rid].get(self._ckey(vec))
        return 0 if b is None else len(b)

    @torch.no_grad()
    def predict_batch(
        self, x: torch.Tensor, rid: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r = self.active_regime if rid is None else rid
        gate = self.regime_gates[r]
        preds = torch.stack([h(x, gate) for h in self.heads], dim=0)
        return preds.mean(dim=0), preds.std(dim=0, unbiased=False)

    @torch.no_grad()
    def emit_symbol(self, private_aura: int, explore: bool = True) -> int:
        """Emit a raw meaningless binary symbol {0, 1} from the neural vocal organ."""
        self.last_observed_aura = private_aura
        if not self.enable_comms:
            self.last_emitted_msg = 0
            return 0
        x = torch.tensor([[1.0, 0.0] if private_aura == 0 else [0.0, 1.0]], dtype=torch.float32)
        logits = self.vocal(x, self.regime_gates[self.active_regime])[0]
        probs = F.softmax(logits, dim=-1)
        if explore and self.rng.random() < 0.04:
            msg = self.rng.randint(0, 1)
        else:
            # Stochastic sampling early, greedy once confident
            if float(probs.max().item()) > 0.85 or not explore:
                msg = int(probs.argmax().item())
            else:
                msg = 0 if self.rng.random() < float(probs[0].item()) else 1
        self.last_emitted_msg = msg
        return msg

    @torch.no_grad()
    def vocal_probabilities(self, rid: Optional[int] = None) -> Dict[str, List[float]]:
        r = self.active_regime if rid is None else rid
        gate = self.regime_gates[r]
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        probs = F.softmax(self.vocal(x, gate), dim=-1).tolist()
        return {
            "aura_0_probs": [round(probs[0][0], 4), round(probs[0][1], 4)],
            "aura_1_probs": [round(probs[1][0], 4), round(probs[1][1], 4)],
        }

    def update_vocal_from_social_outcome(
        self, private_aura: int, emitted_msg: int, social_reward: float
    ) -> None:
        """Permutation-symmetric REINFORCE + Marginal Entropy MI pressure (Eccles et al. 2019).

        Maximizing marginal entropy H(0.5 * (p(.|aura=0) + p(.|aura=1))) prevents babbling collapse
        while remaining 100% permutation-symmetric between {0=Safe, 1=Toxic} and {1=Safe, 0=Toxic}!
        """
        if not self.enable_comms:
            return
        gate = self.regime_gates[self.active_regime]
        active_mask = gate > 0.5
        x_both = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

        for _ in range(3):
            self.vocal_opt.zero_grad()
            logits_both = self.vocal(x_both, gate)
            log_probs_both = F.log_softmax(logits_both, dim=-1)
            probs_both = F.softmax(logits_both, dim=-1)

            # Symmetric mutual-information regularizer: H(marginal) - 0.35 * H(conditional)
            p_marg = 0.5 * (probs_both[0] + probs_both[1])
            h_marg = -(p_marg * torch.log(p_marg.clamp_min(1e-6))).sum()
            h_cond = -(probs_both * log_probs_both).sum(dim=-1).mean()
            mi_bonus = h_marg - 0.35 * h_cond

            pg_loss = -(social_reward * log_probs_both[private_aura, emitted_msg])
            loss = pg_loss - 0.65 * mi_bonus
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.vocal.parameters(), 2.0)

            if self.enable_circuit_gating:
                with torch.no_grad():
                    w1_old = self.vocal.fc1.weight.clone()
                    b1_old = self.vocal.fc1.bias.clone()
                    w2_old = self.vocal.fc2.weight.clone()
                self.vocal_opt.step()
                with torch.no_grad():
                    self.vocal.fc1.weight[~active_mask] = w1_old[~active_mask]
                    self.vocal.fc1.bias[~active_mask] = b1_old[~active_mask]
                    self.vocal.fc2.weight[:, ~active_mask] = w2_old[:, ~active_mask]
            else:
                self.vocal_opt.step()
        self.vocal_updates += 1

    def _bfs_step(
        self, start: Tuple[int, int], goal: Tuple[int, int], size: int, blocked: set
    ) -> int:
        if start == goal:
            return 0
        q = deque([(start, None)])
        vis = {start}
        while q:
            (r, c), fa = q.popleft()
            for act in (1, 2, 3, 4):
                dr, dc = ACTION_DELTAS[act]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < size and 0 <= nc < size):
                    continue
                nxt = (nr, nc)
                if nxt in vis:
                    continue
                if nxt != goal and nxt in blocked:
                    continue
                first = act if fa is None else fa
                if nxt == goal:
                    return first
                vis.add(nxt)
                q.append((nxt, first))
        dr = goal[0] - start[0]
        dc = goal[1] - start[1]
        if abs(dr) >= abs(dc):
            return 2 if dr > 0 else (1 if dr < 0 else 0)
        return 4 if dc > 0 else (3 if dc < 0 else 0)

    def decide(self, world: DualSocialWorld, partner_msg: int) -> SocialDecision:
        visible = world.get_visible_objects(self.agent_id, partner_msg)
        if not visible:
            return SocialDecision(self.rng.choice([1, 2, 3, 4]), None, None, 0.0, 0.0, 0.0)

        rid = self.active_regime
        x = torch.tensor([v[2] for v in visible], dtype=torch.float32)
        r_mean_t, r_std_t = self.predict_batch(x, rid)
        r_mean = r_mean_t.tolist()
        r_std_raw = r_std_t.tolist()

        r_std = []
        for idx, (_, _, vec) in enumerate(visible):
            vc = self._visits(rid, vec)
            u = r_std_raw[idx]
            if vc == 0:
                u = max(u, 15.0)
            elif vc == 1:
                u = max(u, 5.0)
            r_std.append(u)

        energy = world.energies[self.agent_id]
        has_good = max(r_mean) >= 12.0
        if self.regime_exp_count[rid] < 10 or not has_good:
            beta = 3.2
        elif energy >= 55.0:
            beta = 2.0
        elif energy <= 32.0:
            beta = -1.6
        else:
            beta = -1.6 + ((energy - 32.0) / 23.0) * 3.6

        my_pos = world.positions[self.agent_id]
        tc = world.metabolic_cost * 1.15
        best_score = -1e9
        best_idx = 0
        for i, (pos, _, _) in enumerate(visible):
            d = abs(pos[0] - my_pos[0]) + abs(pos[1] - my_pos[1])
            sc = r_mean[i] + beta * r_std[i] - tc * d + self.rng.uniform(-0.08, 0.08)
            if sc > best_score:
                best_score = sc
                best_idx = i

        goal_pos, goal_obj, _ = visible[best_idx]
        blocked = {
            visible[i][0]
            for i in range(len(visible))
            if i != best_idx and r_mean[i] < -10.0
        }
        act = self._bfs_step(my_pos, goal_pos, world.size, blocked)
        return SocialDecision(
            action=act,
            target_pos=goal_pos,
            target_obj=goal_obj,
            expected_reward=r_mean[best_idx],
            epistemic_uncertainty=r_std[best_idx],
            expected_efe=best_score,
        )

    def _cluster_contradicts(self, rid: int, vec: List[float], true_de: float) -> bool:
        b = self.regime_clusters[rid].get(self._ckey(vec))
        if not b or len(b) < 2:
            return False
        past_r = sum(item[1] for item in b) / len(b)
        return abs(true_de - past_r) > 30.0

    def _sample_balanced(self, rid: int, k: int = 24) -> List[Tuple[List[float], float]]:
        clusters = self.regime_clusters[rid]
        if not clusters:
            return []
        keys = list(clusters.keys())
        self.rng.shuffle(keys)
        batch = []
        for key in keys:
            b = clusters[key]
            batch.append(b[self.rng.randrange(len(b))])
            if len(batch) >= k:
                return batch
        while len(batch) < k:
            b = clusters[self.rng.choice(keys)]
            batch.append(b[self.rng.randrange(len(b))])
        return batch

    def _train_world(self, rid: int, batch: List[Tuple[List[float], float]], steps: int = 3) -> None:
        if not batch:
            return
        x = torch.tensor([b[0] for b in batch], dtype=torch.float32)
        y = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        gate = self.regime_gates[rid]
        active_mask = gate > 0.5

        for _ in range(steps):
            for head, opt in zip(self.heads, self.world_opts):
                opt.zero_grad()
                pred = head(x, gate)
                loss = F.smooth_l1_loss(pred / 40.0, y / 40.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if self.enable_circuit_gating:
                    with torch.no_grad():
                        w1_old = head.fc1.weight.clone()
                        b1_old = head.fc1.bias.clone()
                        w2_old = head.fc2.weight.clone()
                    opt.step()
                    with torch.no_grad():
                        head.fc1.weight[~active_mask] = w1_old[~active_mask]
                        head.fc1.bias[~active_mask] = b1_old[~active_mask]
                        head.fc2.weight[:, ~active_mask] = w2_old[:, ~active_mask]
                else:
                    opt.step()

    def _store(self, rid: int, vec: List[float], de: float) -> None:
        key = self._ckey(vec)
        cs = self.regime_clusters[rid]
        if key not in cs:
            cs[key] = deque(maxlen=self.max_per_cluster)
        cs[key].append((vec, de))

    def learn_world(
        self,
        world: DualSocialWorld,
        tick: int,
        obj_type: int,
        partner_msg: int,
        true_delta_e: float,
    ) -> float:
        vec = world.build_sensory_input(self.agent_id, obj_type, partner_msg)
        x = torch.tensor([vec], dtype=torch.float32)
        r_mean_t, _ = self.predict_batch(x, self.active_regime)
        pred_r = float(r_mean_t[0].item())
        surprise = abs(true_delta_e - pred_r)
        self.last_surprise = surprise

        # Detect causal world law inversion ONLY on Orbs (not on unaligned partner Pods while vocal organ is still learning!)
        is_orb = obj_type not in (OBJ_POD_FOR_A, OBJ_POD_FOR_B)
        if self.enable_circuit_gating and is_orb and self._cluster_contradicts(self.active_regime, vec, true_delta_e):
            best_alt: Optional[int] = None
            best_err = 1e9
            for alt_id in range(len(self.regime_gates)):
                if alt_id == self.active_regime:
                    continue
                alt_r, _ = self.predict_batch(x, alt_id)
                err = abs(true_delta_e - float(alt_r[0].item()))
                if self.regime_exp_count[alt_id] >= 8 and err < 20.0 and err < best_err:
                    best_err = err
                    best_alt = alt_id
            if best_alt is not None:
                old_r = self.active_regime
                self.active_regime = best_alt
                self.regime_switches.append(
                    {
                        "tick": tick,
                        "event": "recall_old_regime",
                        "from": old_r,
                        "to": best_alt,
                        "surprise": round(surprise, 2),
                        "obj": OBJ_NAMES[obj_type],
                        "season": world.season,
                    }
                )
            elif len(self.regime_gates) < self.max_regimes:
                old_r = self.active_regime
                new_r = len(self.regime_gates)
                self.regime_gates.append(self._make_gate(new_r))
                self.regime_clusters[new_r] = {}
                self.regime_exp_count[new_r] = 0
                self.active_regime = new_r
                self.regime_switches.append(
                    {
                        "tick": tick,
                        "event": "spawn_new_regime",
                        "from": old_r,
                        "to": new_r,
                        "surprise": round(surprise, 2),
                        "obj": OBJ_NAMES[obj_type],
                        "season": world.season,
                    }
                )

        rid = self.active_regime
        self._store(rid, vec, true_delta_e)
        self.regime_exp_count[rid] += 1

        batch = self._sample_balanced(rid, k=24)
        batch.append((vec, true_delta_e))
        batch.append((vec, true_delta_e))
        self._train_world(rid, batch, steps=4 if self.regime_exp_count[rid] < 30 else 2)
        return surprise

    def dmn_replay(self) -> None:
        rid = self.active_regime
        if len(self.regime_clusters[rid]) < 3:
            return
        self._train_world(rid, self._sample_balanced(rid, k=28), steps=2)
        self.dmn_replays += 1
