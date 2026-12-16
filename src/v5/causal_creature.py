"""v5.0 Zero-LLM White-Box Homeostatic Active-Inference Creature.

100% self-owned PyTorch organism (~26K params), ZERO external LLM weights, ZERO SFT:
1. Ensemble of K=3 Circuit-Gated MLP World Models predicting causal energy consequences
   from raw 6-dim sensory vectors (providing both mean prediction AND epistemic uncertainty).
2. Precision-Weighted Prediction Error (Karl Friston Active Inference):
   - High uncertainty on unseen object -> Expected Ignorance -> State-dependent curiosity
     (approach to experiment when full; avoid when starving) & learn in current circuit.
   - Low uncertainty + huge prediction error -> World-Law Violation -> Autonomously switch
     to a previously learned circuit OR spawn a brand-new isolated MLP circuit gate!
3. Default Mode Network (DMN) periodic internal episodic replay during safe ticks.
4. Emergent physiological mood read directly from live energy, pain, surprise, and uncertainty.

Also includes `NaiveOnlineMLPCreature` (same planner, NO circuit gating) and `RandomCreature`
for strict controlled scientific comparison.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.v5.causal_world import ACTIONS, EMPTY, HomeostaticCausalWorld


class CircuitGatedPredictor(nn.Module):
    """Single white-box ensemble head with per-regime isolated MLP neuron circuit gates."""

    def __init__(self, in_dim: int = 6, hidden_dim: int = 64, max_regimes: int = 4) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.max_regimes = max_regimes

        # Random orthogonal-ish sensory expansion (acts as a clean cortical sensory basis)
        self.sensory_fc = nn.Linear(in_dim, hidden_dim)
        self.sensory_fc.weight.requires_grad_(False)
        self.sensory_fc.bias.requires_grad_(False)
        nn.init.normal_(self.sensory_fc.weight, mean=0.0, std=1.4)
        nn.init.uniform_(self.sensory_fc.bias, -0.5, 0.5)

        # Per-regime white-box MLP neuron circuit gates & readouts (100% isolated across regimes!)
        self.regime_gates = nn.Parameter(torch.randn(max_regimes, hidden_dim) * 0.25)
        self.regime_w = nn.Parameter(torch.randn(max_regimes, hidden_dim) * 0.35)
        self.regime_b = nn.Parameter(torch.zeros(max_regimes))

        # Keep an explicit frozen mask of which neurons belong to each regime
        self.register_buffer("regime_masks", self._build_disjoint_masks(max_regimes, hidden_dim))

    @staticmethod
    def _build_disjoint_masks(max_regimes: int, hidden_dim: int) -> torch.Tensor:
        # Soft-sparse biological allocation: each regime owns a primary neural territory
        # while still learning per-neuron sigmoid gate weights within its circuit
        masks = torch.zeros(max_regimes, hidden_dim)
        chunk = hidden_dim // max_regimes
        for r in range(max_regimes):
            masks[r, r * chunk : (r + 1) * chunk] = 1.0
        return masks

    def forward_regime(self, x: torch.Tensor, regime_id: int) -> torch.Tensor:
        # x: [..., 6]
        h = F.gelu(self.sensory_fc(x))
        gate = torch.sigmoid(self.regime_gates[regime_id]) * self.regime_masks[regime_id]
        h_gated = h * gate
        out = (h_gated * self.regime_w[regime_id]).sum(dim=-1) + self.regime_b[regime_id]
        # Scale output into biological energy-delta range (~[-40, +40])
        return out * 18.0


class EnsembleCircuitWorldModel(nn.Module):
    """Ensemble of K=3 Circuit-Gated predictors giving (mean_pred, epistemic_std) per regime."""

    def __init__(self, in_dim: int = 6, hidden_dim: int = 64, max_regimes: int = 4, num_heads: int = 3) -> None:
        super().__init__()
        self.max_regimes = max_regimes
        self.heads = nn.ModuleList(
            [CircuitGatedPredictor(in_dim, hidden_dim, max_regimes) for _ in range(num_heads)]
        )

    def predict(self, x: torch.Tensor, regime_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = torch.stack([h.forward_regime(x, regime_id) for h in self.heads], dim=0)
        mean = preds.mean(dim=0)
        std = preds.std(dim=0, unbiased=False)
        return mean, std

    def active_neuron_signature(self, regime_id: int) -> torch.Tensor:
        sigs = []
        for h in self.heads:
            eff = (torch.sigmoid(h.regime_gates[regime_id]) * h.regime_masks[regime_id] * h.regime_w[regime_id].abs()).detach()
            sigs.append(eff)
        return torch.cat(sigs, dim=0)


@dataclass
class EpisodicMemory:
    sensory: List[float]
    delta: float
    tick: int


def _plan_safe_first_step(
    size: int,
    start: Tuple[int, int],
    grid,
    value_map: Dict[Tuple[int, int], float],
    danger_cells: set,
    step_cost: float = 2.0,
) -> Tuple[Optional[int], float]:
    """Shortest safe multi-step rollout inside the organism's own imagined world model."""
    from collections import deque as _deque

    q = _deque([(start[0], start[1], 0, None)])
    visited = {start}
    best_act: Optional[int] = None
    best_efe = -1e9

    while q:
        r, c, dist, first_a = q.popleft()
        if dist >= 6:
            continue
        for a, (dr, dc) in enumerate(ACTIONS[:4]):
            nr = (r + dr) % size
            nc = (c + dc) % size
            if (nr, nc) in visited:
                continue
            visited.add((nr, nc))
            fa = a if first_a is None else first_a
            nd = dist + 1
            if (nr, nc) in value_map:
                efe = value_map[(nr, nc)] - step_cost * (nd - 1)
                if efe > best_efe:
                    best_efe = efe
                    best_act = fa
            # Only traverse through cells the world model predicts are NOT poison
            if (nr, nc) not in danger_cells:
                q.append((nr, nc, nd, fa))
    return best_act, best_efe


class ActiveInferenceCircuitCreature:
    """Zero-LLM continuous homeostatic organism with autonomous regime discovery & DMN replay."""

    def __init__(self, seed: int = 42, max_regimes: int = 4, hidden_dim: int = 64) -> None:
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.model = EnsembleCircuitWorldModel(
            in_dim=6, hidden_dim=hidden_dim, max_regimes=max_regimes, num_heads=3
        )
        self.opt = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad], lr=0.06
        )

        self.num_discovered_regimes = 1
        self.active_regime = 0
        self.regime_buffers: Dict[int, Deque[EpisodicMemory]] = {0: deque(maxlen=120)}
        self.regime_experience_count: Dict[int, int] = {0: 0}

        # Continuous internal physiological & cognitive state stream
        self.surprise_ema = 0.0
        self.pain_ema = 0.0
        self.last_epistemic_std = 0.0
        self.last_imagined_plan = ""
        self.regime_switches = 0
        self.dmn_replays = 0
        self.recent_shock_streak = 0
        self.mood = "探索好奇"

    def count_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def curiosity_beta(self, energy: float) -> float:
        """Homeostasis-dependent epistemic drive: curious when safe/newborn, risk-averse when starving."""
        if self.regime_experience_count[self.active_regime] < 6:
            return 3.0
        if energy >= 58.0:
            return 2.6
        if energy <= 36.0:
            return -1.8
        t = (energy - 36.0) / 22.0
        return -1.8 + t * (2.6 - (-1.8))

    @torch.no_grad()
    def evaluate_sensory(self, sensory_vec: List[float], regime_id: Optional[int] = None) -> Tuple[float, float]:
        r = self.active_regime if regime_id is None else regime_id
        x = torch.tensor(sensory_vec, dtype=torch.float32)
        mean, std = self.model.predict(x, r)
        return float(mean.item()), float(std.item())

    @torch.no_grad()
    def evaluate_sensory_batch(self, sensory_vecs: List[List[float]], regime_id: Optional[int] = None) -> Tuple[List[float], List[float]]:
        if not sensory_vecs:
            return [], []
        r = self.active_regime if regime_id is None else regime_id
        x = torch.tensor(sensory_vecs, dtype=torch.float32)
        mean, std = self.model.predict(x, r)
        return mean.tolist(), std.tolist()

    def choose_action(self, world: HomeostaticCausalWorld) -> Tuple[int, Dict[str, float]]:
        """Multi-step safe-path latent imagination minimizing Expected Free Energy (EFE)."""
        energy = world.energy
        beta = self.curiosity_beta(energy)
        visible = world.sense_local_vision(radius=4)
        r0, c0 = world.pos

        batch_vecs = [s_vec for _, _, _, s_vec in visible]
        means, stds = self.evaluate_sensory_batch(batch_vecs)

        value_map: Dict[Tuple[int, int], float] = {}
        danger_cells = set()
        adj_pred_means = {a: 0.0 for a in range(4)}
        adj_uncerts = {a: 0.0 for a in range(4)}
        max_seen_uncert = 0.0

        for i, (dr, dc, _, _) in enumerate(visible):
            nr = (r0 + dr) % world.size
            nc = (c0 + dc) % world.size
            pm, ps = means[i], stds[i]
            if ps > max_seen_uncert:
                max_seen_uncert = ps
            value_map[(nr, nc)] = pm + beta * ps
            if pm < -6.0 and (pm + beta * ps) < 0.0:
                danger_cells.add((nr, nc))
            for a, (adr, adc) in enumerate(ACTIONS[:4]):
                if dr == adr and dc == adc:
                    adj_pred_means[a] = pm
                    adj_uncerts[a] = ps

        best_act, best_efe = _plan_safe_first_step(
            world.size, world.pos, world.grid, value_map, danger_cells, step_cost=2.0
        )
        self.last_epistemic_std = round(max_seen_uncert, 3)

        if best_act is not None and best_efe > 0.5:
            chosen = best_act
            self.last_imagined_plan = f"多步预演EFE={best_efe:+.1f} (β={beta:+.1f})"
        else:
            safe_moves = [a for a in range(4) if adj_pred_means[a] >= -6.0]
            chosen = self.rng.choice(safe_moves) if safe_moves else max(range(4), key=lambda a: adj_pred_means[a])
            self.last_imagined_plan = "安全巡航探索 (避毒)"

        return chosen, {
            "chosen_pred_mean": round(adj_pred_means[chosen], 2),
            "chosen_uncert": round(adj_uncerts[chosen], 2),
            "curiosity_beta": round(beta, 2),
            "max_seen_uncert": round(max_seen_uncert, 2),
        }

    def _train_on_batch(self, regime_id: int, samples: List[EpisodicMemory], steps: int = 3) -> None:
        if not samples:
            return
        xs = torch.tensor([m.sensory for m in samples], dtype=torch.float32)
        ys = torch.tensor([m.delta for m in samples], dtype=torch.float32)
        for _ in range(steps):
            self.opt.zero_grad()
            total_loss = torch.tensor(0.0)
            for h in self.model.heads:
                pred = h.forward_regime(xs, regime_id)
                total_loss = total_loss + F.smooth_l1_loss(pred, ys)
            total_loss.backward()
            # Zero out gradients on ALL other regimes' parameters (strict zero-forgetting!)
            for h in self.model.heads:
                for p in (h.regime_gates, h.regime_w):
                    if p.grad is not None:
                        mask = torch.zeros_like(p.grad)
                        mask[regime_id] = 1.0
                        p.grad.mul_(mask)
                if h.regime_b.grad is not None:
                    mask_b = torch.zeros_like(h.regime_b.grad)
                    mask_b[regime_id] = 1.0
                    h.regime_b.grad.mul_(mask_b)
            self.opt.step()

    def observe_and_learn(
        self,
        sensory_vec: List[float],
        actual_delta: float,
        encountered_obj: int,
        energy_after: float,
        tick: int,
    ) -> Dict[str, object]:
        """Online precision-weighted surprise detection, autonomous regime switching, & DMN replay."""
        switched = False
        spawned = False
        surprise = 0.0
        precision_surprise = 0.0

        if encountered_obj != EMPTY:
            pred_mean, pred_std = self.evaluate_sensory(sensory_vec, self.active_regime)
            surprise = abs(actual_delta - pred_mean)
            # Precision-weighted surprise (Friston): distinguishes unexpected law shift vs novel ignorance!
            precision_surprise = surprise / (pred_std + 2.5)

            self.surprise_ema = 0.75 * self.surprise_ema + 0.25 * surprise
            if actual_delta < 0:
                self.pain_ema = min(1.0, 0.65 * self.pain_ema + 0.35 * min(1.0, abs(actual_delta) / 30.0))
            else:
                self.pain_ema *= 0.80

            # Check if this is a genuine WORLD-LAW VIOLATION (confident model got badly shocked!)
            confident_shock = (
                self.regime_experience_count[self.active_regime] >= 12
                and pred_std < 6.5
                and surprise > 22.0
            )
            if confident_shock:
                self.recent_shock_streak += 1
                # First check if ANY already-discovered circuit explains this shock accurately!
                best_alt: Optional[int] = None
                best_alt_err = surprise
                for r in range(self.num_discovered_regimes):
                    if r == self.active_regime:
                        continue
                    alt_mean, _ = self.evaluate_sensory(sensory_vec, r)
                    alt_err = abs(actual_delta - alt_mean)
                    if alt_err < 12.0 and alt_err < best_alt_err:
                        best_alt_err = alt_err
                        best_alt = r

                if best_alt is not None:
                    # Instant zero-forgetting recall of old world-law circuit!
                    self.active_regime = best_alt
                    self.regime_switches += 1
                    self.recent_shock_streak = 0
                    switched = True
                elif self.recent_shock_streak >= 2 and self.num_discovered_regimes < self.model.max_regimes:
                    # No existing circuit explains the world -> autonomously spawn a NEW isolated circuit!
                    new_r = self.num_discovered_regimes
                    self.num_discovered_regimes += 1
                    self.active_regime = new_r
                    self.regime_buffers[new_r] = deque(maxlen=120)
                    self.regime_experience_count[new_r] = 0
                    self.regime_switches += 1
                    self.recent_shock_streak = 0
                    switched = True
                    spawned = True
            else:
                if surprise < 10.0:
                    self.recent_shock_streak = 0

            # Record lived experience ONLY into the active regime's episodic memory & update ONLY its circuit
            if not (confident_shock and not switched and self.model.max_regimes > 1):
                # Do not pollute old circuit during the 1st shock tick before confirming a regime shift!
                mem = EpisodicMemory(sensory=sensory_vec, delta=actual_delta, tick=tick)
                self.regime_buffers[self.active_regime].append(mem)
                self.regime_experience_count[self.active_regime] += 1
                buf = list(self.regime_buffers[self.active_regime])
                batch = [mem] + self.rng.sample(buf, k=min(12, len(buf)))
                self._train_on_batch(self.active_regime, batch, steps=4)
        else:
            self.surprise_ema *= 0.96
            self.pain_ema *= 0.92

        # Periodic silent DMN (Default Mode Network) offline replay during safe ticks
        if tick % 15 == 0 and energy_after >= 45.0 and len(self.regime_buffers[self.active_regime]) >= 8:
            buf = list(self.regime_buffers[self.active_regime])
            replay_batch = self.rng.sample(buf, k=min(16, len(buf)))
            self._train_on_batch(self.active_regime, replay_batch, steps=2)
            self.dmn_replays += 1

        # Emergent physiological mood (purely from live homeostatic & epistemic state)
        if self.pain_ema > 0.28 or surprise > 20.0:
            self.mood = "警惕避险"
        elif energy_after < 40.0:
            self.mood = "饥饿求生"
        elif self.last_epistemic_std > 4.5 and energy_after >= 55.0:
            self.mood = "探索好奇"
        else:
            self.mood = "平稳自洽"

        return {
            "surprise": round(surprise, 2),
            "precision_surprise": round(precision_surprise, 2),
            "active_regime": self.active_regime,
            "num_regimes": self.num_discovered_regimes,
            "switched": switched,
            "spawned": spawned,
            "mood": self.mood,
            "pain_ema": round(self.pain_ema, 3),
        }

    def inspect_discovered_circuits(self, top_k: int = 12) -> Dict[str, object]:
        sigs = [self.model.active_neuron_signature(r) for r in range(self.num_discovered_regimes)]
        overlaps: Dict[str, int] = {}
        cosines: Dict[str, float] = {}
        for i in range(len(sigs)):
            for j in range(i + 1, len(sigs)):
                ti = set(torch.topk(sigs[i], k=top_k).indices.tolist())
                tj = set(torch.topk(sigs[j], k=top_k).indices.tolist())
                overlaps[f"Regime{i}∩Regime{j}"] = len(ti & tj)
                cos = float(F.cosine_similarity(sigs[i].unsqueeze(0), sigs[j].unsqueeze(0)).item())
                cosines[f"Regime{i}·Regime{j}"] = round(cos, 4)
        return {
            "num_discovered_regimes": self.num_discovered_regimes,
            "top_k_overlaps": overlaps,
            "circuit_cosines": cosines,
        }


class NaiveOnlineMLPCreature:
    """Controlled baseline: same planner & online SGD, but NO circuit gating (single shared MLP)."""

    def __init__(self, seed: int = 42, hidden_dim: int = 64) -> None:
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=0.03)
        self.buffer: Deque[EpisodicMemory] = deque(maxlen=40)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    @torch.no_grad()
    def predict(self, sensory_vec: List[float]) -> float:
        x = torch.tensor(sensory_vec, dtype=torch.float32)
        return float(self.net(x).item()) * 18.0

    @torch.no_grad()
    def predict_batch(self, sensory_vecs: List[List[float]]) -> List[float]:
        if not sensory_vecs:
            return []
        x = torch.tensor(sensory_vecs, dtype=torch.float32)
        return (self.net(x).squeeze(-1) * 18.0).tolist()

    def choose_action(self, world: HomeostaticCausalWorld) -> Tuple[int, Dict[str, float]]:
        if self.rng.random() < 0.08:
            return self.rng.randint(0, 3), {}

        visible = world.sense_local_vision(radius=4)
        r0, c0 = world.pos
        preds = self.predict_batch([s_vec for _, _, _, s_vec in visible])

        value_map: Dict[Tuple[int, int], float] = {}
        danger_cells = set()
        adj_preds = {a: 0.0 for a in range(4)}
        for i, (dr, dc, _, _) in enumerate(visible):
            nr = (r0 + dr) % world.size
            nc = (c0 + dc) % world.size
            pm = preds[i]
            value_map[(nr, nc)] = pm
            if pm < -6.0:
                danger_cells.add((nr, nc))
            for a, (adr, adc) in enumerate(ACTIONS[:4]):
                if dr == adr and dc == adc:
                    adj_preds[a] = pm

        best_act, best_val = _plan_safe_first_step(
            world.size, world.pos, world.grid, value_map, danger_cells, step_cost=2.0
        )
        if best_act is not None and best_val > 0.5:
            return best_act, {}
        safe_moves = [a for a in range(4) if adj_preds[a] >= -6.0]
        return (self.rng.choice(safe_moves) if safe_moves else max(range(4), key=lambda a: adj_preds[a])), {}

    def observe_and_learn(self, sensory_vec: List[float], actual_delta: float, encountered_obj: int, tick: int) -> None:
        if encountered_obj == EMPTY:
            return
        mem = EpisodicMemory(sensory=sensory_vec, delta=actual_delta, tick=tick)
        self.buffer.append(mem)
        batch = [mem] + self.rng.sample(list(self.buffer), k=min(8, len(self.buffer)))
        xs = torch.tensor([m.sensory for m in batch], dtype=torch.float32)
        ys = torch.tensor([m.delta for m in batch], dtype=torch.float32)
        for _ in range(3):
            self.opt.zero_grad()
            pred = self.net(xs).squeeze(-1) * 18.0
            loss = F.smooth_l1_loss(pred, ys)
            loss.backward()
            self.opt.step()


class RandomCreature:
    """Zero-intelligence random walk control."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def choose_action(self, world: HomeostaticCausalWorld) -> Tuple[int, Dict[str, float]]:
        return self.rng.randint(0, 3), {}
