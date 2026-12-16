"""TinyThinkLab v5.5: Deep Active-Inference Thought-Chain & Grounded Signaling Organism.

Zero LLM, zero SFT, 3,672 trainable PyTorch parameters!
Key cognitive mechanisms:
1. Joint World Model Ensemble (K=3, SiLU): Predicts BOTH immediate metabolic outcome `Delta E`
   AND next internal bodily state `s'` from raw 12-dim `(obj_features, self_state, signal)`.
2. 2-Step Internal Mental Rollout (Thought Chain): Simulates `(obj_1 -> imagined_s1 -> obj_2)`
   inside its own neural world model before moving, discovering zero-reward tool pickup
   (`Crystal -> Vault`) purely from expected free energy.
3. Strictly Disjoint Per-Regime Circuit Gating (`fc2` bias-free, orthogonal 24-neuron slices)
   + Memory-Verified Causal Volatility Detection: Distinguishes *novelty* (unseen cluster)
   from *causal law inversion* (contradiction against previously verified transitions in the
   same sensory cluster), spawning an isolated circuit on inversion and recalling old circuits
   in 1 tick with mathematically 0.0000 weight interference.
4. Cluster-Balanced Hippocampal Episodic Memory & Grounded Signaling: Keeps balanced exemplars
   per continuous sensory cluster so rare grounded signals (`SIG_PING` vs `SIG_WARN`) on
   visually identical Mystery Boxes are never drowned out by common transitions.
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

from src.v5.multistep_world import (
    ACTION_DELTAS,
    CausalChainWorld,
    NUM_INTERNAL_STATES,
    OBJ_MYSTERY_BOX,
    OBJECT_NAMES,
    SIG_PING,
    SIG_WARN,
    SIGNAL_NAMES,
    STATE_EMPTY,
    STATE_NAMES,
)


class DisjointWorldModelHead(nn.Module):
    """Tiny 12 -> 72 -> 4 world model head with strictly isolated per-regime SiLU slices.

    Outputs: [pred_energy_delta (1), next_state_logits (3)].
    Using `SiLU` prevents dead-neuron collapse on sharp negative shocks; `bias=False` on `fc2`
    guarantees 100% mathematical zero-gradient isolation between disjoint regime circuits.
    """

    def __init__(self, in_dim: int = 12, hidden_dim: int = 72) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1 + NUM_INTERNAL_STATES, bias=False)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc1.bias)
        nn.init.uniform_(self.fc2.weight, -0.20, 0.20)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(x)) * gate
        out = self.fc2(h)
        pred_delta = out[..., 0] * 40.0
        state_logits = out[..., 1:]
        return pred_delta, state_logits


@dataclass
class ThoughtDecision:
    action: int
    plan_type: str               # "2step_chain" | "1step_direct" | "explore_wander"
    step1_pos: Optional[Tuple[int, int]]
    step1_obj: Optional[int]
    imagined_mid_state: Optional[int]
    step2_pos: Optional[Tuple[int, int]]
    step2_obj: Optional[int]
    expected_efe: float
    expected_reward: float
    epistemic_uncertainty: float
    outgoing_signal: str
    thought_text: str


@dataclass
class RegimeSwitchRecord:
    tick: int
    event: str                   # "spawn_new_regime" | "recall_old_regime"
    from_regime: int
    to_regime: int
    surprise: float
    encountered_obj: str
    season: str


class DeepActiveChainCreature:
    """3,672-param zero-LLM organism with 2-step mental rollout + disjoint circuit gating.

    Controlled scientific ablations:
    - `allow_multistep_rollout=False` -> Ablation A (`one_step_circuit`: circuit gating, NO 2-step chain)
    - `enable_circuit_gating=False`   -> Ablation B (`naive_chain_mlp`: 2-step chain, NO circuit gating)
    """

    def __init__(
        self,
        in_dim: int = 12,
        hidden_dim: int = 72,
        ensemble_size: int = 3,
        max_regimes: int = 3,
        lr: float = 0.018,
        seed: int = 42,
        allow_multistep_rollout: bool = True,
        enable_circuit_gating: bool = True,
    ) -> None:
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.ensemble_size = ensemble_size
        self.max_regimes = max_regimes if enable_circuit_gating else 1
        self.allow_multistep_rollout = allow_multistep_rollout
        self.enable_circuit_gating = enable_circuit_gating
        self.rng = random.Random(seed)
        torch.manual_seed(seed)

        self.heads = nn.ModuleList(
            [DisjointWorldModelHead(in_dim, hidden_dim) for _ in range(ensemble_size)]
        )
        self.optimizers = [torch.optim.Adam(h.parameters(), lr=lr) for h in self.heads]

        # Strictly disjoint hidden slices per regime (24 neurons each for H=72, max_regimes=3)
        self.slice_size = hidden_dim // max_regimes if enable_circuit_gating else hidden_dim
        self.regime_gates: List[torch.Tensor] = [self._make_gate(0)]
        self.active_regime: int = 0

        # Cluster-balanced hippocampal episodic memory per regime:
        # maps quantized sensory cluster key -> deque of recent (vec, delta_e, next_state)
        self.regime_clusters: Dict[int, Dict[Tuple[int, ...], deque]] = {0: {}}
        self.regime_exp_count: Dict[int, int] = {0: 0}
        self.max_per_cluster: int = 5

        # Telemetry & neuroscience diagnostics
        self.regime_switches: List[RegimeSwitchRecord] = []
        self.dmn_replay_count: int = 0
        self.last_surprise: float = 0.0
        self.just_switched_tick: int = -1
        self.signal_counts: Dict[str, int] = {}
        self.chain_plan_ticks: int = 0
        self.total_decision_ticks: int = 0

    def _make_gate(self, regime_id: int) -> torch.Tensor:
        if not self.enable_circuit_gating:
            return torch.ones(self.hidden_dim)
        g = torch.zeros(self.hidden_dim)
        start = regime_id * self.slice_size
        end = min(self.hidden_dim, start + self.slice_size)
        g[start:end] = 1.0
        return g

    def _cluster_key(self, vec: List[float]) -> Tuple[int, ...]:
        """Quantize continuous 12-dim raw sensory vector into a cluster key (zero label peeking!)."""
        return tuple(int(round(v * 5.0)) for v in vec)

    def _cluster_visits(self, regime_id: int, vec: List[float]) -> int:
        key = self._cluster_key(vec)
        bucket = self.regime_clusters[regime_id].get(key)
        return 0 if bucket is None else len(bucket)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.heads.parameters())

    @torch.no_grad()
    def predict_batch(
        self, x_tensor: torch.Tensor, regime_id: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched ensemble prediction -> (r_mean [B], r_std [B], s_probs [B, 3], s_pred [B])."""
        rid = self.active_regime if regime_id is None else regime_id
        gate = self.regime_gates[rid]
        r_preds = []
        s_probs_list = []
        for head in self.heads:
            r_hat, s_logits = head(x_tensor, gate)
            r_preds.append(r_hat)
            s_probs_list.append(F.softmax(s_logits, dim=-1))
        r_stack = torch.stack(r_preds, dim=0)
        r_mean = r_stack.mean(dim=0)
        r_std = r_stack.std(dim=0, unbiased=False)
        s_probs = torch.stack(s_probs_list, dim=0).mean(dim=0)
        s_pred = s_probs.argmax(dim=-1)
        return r_mean, r_std, s_probs, s_pred

    def _curiosity_beta(self, energy: float, has_profitable_option: bool) -> float:
        """Homeostasis-dependent epistemic curiosity beta(energy)."""
        if self.regime_exp_count[self.active_regime] < 16 or not has_profitable_option:
            return 3.5
        if energy >= 58.0:
            return 2.6
        if energy <= 34.0:
            return -1.6
        frac = (energy - 34.0) / (58.0 - 34.0)
        return -1.6 + frac * (2.6 - (-1.6))

    def _plan_safe_first_step(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        grid_size: int,
        blocked: set,
    ) -> int:
        """Shortest safe BFS path from start to goal avoiding predicted hazards/state-clobberers."""
        if start == goal:
            return 0
        q = deque([(start, None)])
        visited = {start}
        while q:
            (r, c), first_act = q.popleft()
            for act in (1, 2, 3, 4):
                dr, dc = ACTION_DELTAS[act]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                    continue
                nxt = (nr, nc)
                if nxt in visited:
                    continue
                if nxt != goal and nxt in blocked:
                    continue
                fa = act if first_act is None else first_act
                if nxt == goal:
                    return fa
                visited.add(nxt)
                q.append((nxt, fa))
        dr = goal[0] - start[0]
        dc = goal[1] - start[1]
        if abs(dr) >= abs(dc):
            return 2 if dr > 0 else (1 if dr < 0 else 0)
        return 4 if dc > 0 else (3 if dc < 0 else 0)

    def _record_signal(self, sig: str) -> None:
        self.signal_counts[sig] = self.signal_counts.get(sig, 0) + 1

    def decide(self, world: CausalChainWorld) -> ThoughtDecision:
        """Run batched 1-step & 2-step mental rollout inside the neural world model."""
        self.total_decision_ticks += 1
        visible = world.get_visible_objects(radius=16)
        if not visible:
            act = self.rng.choice([1, 2, 3, 4])
            self._record_signal("EXPLORE_WANDER")
            return ThoughtDecision(
                action=act,
                plan_type="explore_wander",
                step1_pos=None,
                step1_obj=None,
                imagined_mid_state=None,
                step2_pos=None,
                step2_obj=None,
                expected_efe=0.0,
                expected_reward=0.0,
                epistemic_uncertainty=0.0,
                outgoing_signal="EXPLORE_WANDER",
                thought_text="视野内无物体，随机巡航搜索。",
            )

        n_obj = len(visible)
        s0 = world.internal_state
        g = world.beacon_signal
        rid = self.active_regime

        # ONE batched forward pass evaluating all N objects across all 3 internal states
        batch_rows: List[List[float]] = []
        visit_counts: List[List[int]] = [[0] * n_obj for _ in range(NUM_INTERNAL_STATES)]
        for s_hyp in range(NUM_INTERNAL_STATES):
            for idx, (_, obj_type, _) in enumerate(visible):
                vec = world.build_sensory_input(obj_type, s_hyp, g)
                batch_rows.append(vec)
                visit_counts[s_hyp][idx] = self._cluster_visits(rid, vec)

        x_all = torch.tensor(batch_rows, dtype=torch.float32)
        r_mean_flat, r_std_flat, _, s_pred_flat = self.predict_batch(x_all, rid)

        r_mean = r_mean_flat.view(NUM_INTERNAL_STATES, n_obj).tolist()
        r_std_raw = r_std_flat.view(NUM_INTERNAL_STATES, n_obj).tolist()
        s_pred = s_pred_flat.view(NUM_INTERNAL_STATES, n_obj).tolist()

        # Epistemic uncertainty floor for genuinely unvisited sensory clusters (prevents overconfident generalization!)
        r_std = [[0.0] * n_obj for _ in range(NUM_INTERNAL_STATES)]
        for s_hyp in range(NUM_INTERNAL_STATES):
            for idx in range(n_obj):
                vc = visit_counts[s_hyp][idx]
                u = r_std_raw[s_hyp][idx]
                if vc == 0:
                    u = max(u, 16.0)
                elif vc == 1:
                    u = max(u, 5.5)
                r_std[s_hyp][idx] = u

        # Determine if we already know a genuinely profitable survival option
        best_pragmatic = max(r_mean[s0])
        if self.allow_multistep_rollout:
            for i in range(n_obj):
                s1 = s_pred[s0][i]
                if s1 != s0 and r_mean[s0][i] > -14.0:
                    for j in range(n_obj):
                        if i != j:
                            val2 = r_mean[s0][i] + r_mean[s1][j]
                            if val2 > best_pragmatic:
                                best_pragmatic = val2

        beta = self._curiosity_beta(world.energy, has_profitable_option=(best_pragmatic >= 18.0))
        travel_cost = world.metabolic_cost * 1.15
        my_pos = world.pos

        # Baseline 0-effort option: STAY (avoids paying -6.0 crystal cost or -24 shock if no 2-step plan exists!)
        best_score = -world.metabolic_cost
        best_plan: Optional[Tuple] = ("stay_idle", -1, None, None, -world.metabolic_cost, 0.0)

        # 1) 1-Step direct options
        for i, (pos_i, obj_i, _) in enumerate(visible):
            d1 = abs(pos_i[0] - my_pos[0]) + abs(pos_i[1] - my_pos[1])
            m1 = r_mean[s0][i]
            u1 = r_std[s0][i]
            score = m1 + beta * u1 - travel_cost * d1 + self.rng.uniform(-0.05, 0.05)
            if score > best_score:
                best_score = score
                best_plan = ("1step_direct", i, None, None, m1, u1)

        # 2) 2-Step Mental Thought Chains: obj_i (even if short-term cost -6!) -> imagined state s1 -> obj_j (+52!)
        if self.allow_multistep_rollout:
            for i, (pos_i, obj_i, _) in enumerate(visible):
                s1 = s_pred[s0][i]
                if s1 == s0:
                    continue
                m1 = r_mean[s0][i]
                u1 = r_std[s0][i]
                if m1 < -14.0:
                    continue
                d1 = abs(pos_i[0] - my_pos[0]) + abs(pos_i[1] - my_pos[1])
                for j, (pos_j, obj_j, _) in enumerate(visible):
                    if j == i:
                        continue
                    m2 = r_mean[s1][j]
                    u2 = r_std[s1][j]
                    d2 = abs(pos_j[0] - pos_i[0]) + abs(pos_j[1] - pos_i[1])
                    score2 = (
                        (m1 + m2)
                        + beta * (0.4 * u1 + u2)
                        - travel_cost * (d1 + d2)
                        + self.rng.uniform(-0.05, 0.05)
                    )
                    if score2 > best_score:
                        best_score = score2
                        best_plan = ("2step_chain", i, s1, j, m1 + m2, 0.4 * u1 + u2)

        assert best_plan is not None
        plan_type, idx1, mid_s, idx2, exp_r, exp_u = best_plan

        if plan_type == "stay_idle":
            out_sig = "DISTRESS_CALL" if world.energy < 35.0 else "WAIT_CONSERVE"
            self._record_signal(out_sig)
            return ThoughtDecision(
                action=0,
                plan_type="stay_idle",
                step1_pos=None,
                step1_obj=None,
                imagined_mid_state=None,
                step2_pos=None,
                step2_obj=None,
                expected_efe=best_score,
                expected_reward=exp_r,
                epistemic_uncertainty=0.0,
                outgoing_signal=out_sig,
                thought_text=f"[{STATE_NAMES[s0]}] → 短期收益均为负，原地观望 (EFE {best_score:+.1f})",
            )

        pos1, obj1, _ = visible[idx1]
        pos2, obj2 = (visible[idx2][0], visible[idx2][1]) if idx2 is not None else (None, None)

        if plan_type == "2step_chain":
            self.chain_plan_ticks += 1

        # Safe BFS obstacles strictly derived from OUR OWN learned world model
        blocked = set()
        for idx, (p, _, _) in enumerate(visible):
            if p == pos1:
                continue
            if r_mean[s0][idx] < -12.0:
                blocked.add(p)
            if s0 != STATE_EMPTY and s_pred[s0][idx] != s0 and r_mean[s0][idx] < 10.0:
                blocked.add(p)

        action = self._plan_safe_first_step(my_pos, pos1, world.size, blocked)

        # Grounded Outgoing Signal directly driven by live internal neural state
        if self.just_switched_tick == world.tick:
            out_sig = "LAW_SHOCK"
        elif world.energy < 32.0 and exp_r < 12.0:
            out_sig = "DISTRESS_CALL"
        elif plan_type == "2step_chain":
            out_sig = "CHAIN_STEP1_TOOL"
        elif s0 != STATE_EMPTY and exp_r >= 22.0:
            out_sig = "CHAIN_STEP2_UNLOCK"
        elif obj1 == OBJ_MYSTERY_BOX and g == SIG_PING and exp_r >= 15.0:
            out_sig = "OBEY_PING_BOX"
        elif beta * exp_u > max(8.0, exp_r):
            out_sig = "CURIOUS_PROBE"
        else:
            out_sig = "FORAGE_SAFE"

        self._record_signal(out_sig)

        if plan_type == "2step_chain" and mid_s is not None and obj2 is not None:
            thought = (
                f"[{STATE_NAMES[s0]}] → 想象先取 {OBJECT_NAMES[obj1]} (→{STATE_NAMES[mid_s]}) "
                f"→ 再开 {OBJECT_NAMES[obj2]} (预测ΔE {exp_r:+.1f}, σ={exp_u:.1f}, EFE {best_score:+.1f})"
            )
        else:
            sig_note = f" | 信号:{SIGNAL_NAMES[g]}" if obj1 == OBJ_MYSTERY_BOX else ""
            thought = (
                f"[{STATE_NAMES[s0]}] → 直奔 {OBJECT_NAMES[obj1]}{sig_note} "
                f"(预测ΔE {exp_r:+.1f}, σ={exp_u:.1f}, EFE {best_score:+.1f})"
            )

        return ThoughtDecision(
            action=action,
            plan_type=plan_type,
            step1_pos=pos1,
            step1_obj=obj1,
            imagined_mid_state=mid_s,
            step2_pos=pos2,
            step2_obj=obj2,
            expected_efe=best_score,
            expected_reward=exp_r,
            epistemic_uncertainty=exp_u,
            outgoing_signal=out_sig,
            thought_text=thought,
        )

    def _cluster_contradicts(
        self, regime_id: int, vec: List[float], true_delta_e: float, true_next_state: int
    ) -> Tuple[bool, float]:
        """Verify whether `regime_id`'s episodic memory for this exact cluster contradicts reality."""
        key = self._cluster_key(vec)
        bucket = self.regime_clusters[regime_id].get(key)
        if not bucket or len(bucket) < 2:
            return False, 0.0
        past_r = sum(item[1] for item in bucket) / len(bucket)
        past_s_match = sum(1 for item in bucket if item[2] == true_next_state) / len(bucket)
        delta_diff = abs(true_delta_e - past_r)
        return (delta_diff > 35.0 or past_s_match < 0.25), delta_diff

    def _cluster_matches(
        self, regime_id: int, vec: List[float], true_delta_e: float, true_next_state: int
    ) -> Tuple[bool, float]:
        """Check if a saved regime's episodic memory accurately matches this observed outcome."""
        key = self._cluster_key(vec)
        bucket = self.regime_clusters[regime_id].get(key)
        if not bucket:
            return False, 1e9
        past_r = sum(item[1] for item in bucket) / len(bucket)
        delta_diff = abs(true_delta_e - past_r)
        s_ok = sum(1 for item in bucket if item[2] == true_next_state) >= (len(bucket) / 2.0)
        return (delta_diff < 18.0 and s_ok), delta_diff

    def _sample_balanced_batch(
        self, regime_id: int, max_samples: int = 36
    ) -> List[Tuple[List[float], float, int]]:
        """Sample evenly across all distinct sensory clusters in `regime_id` (no frequency drowning!)."""
        clusters = self.regime_clusters[regime_id]
        if not clusters:
            return []
        keys = list(clusters.keys())
        self.rng.shuffle(keys)
        batch: List[Tuple[List[float], float, int]] = []
        # Take 1 exemplar from every distinct cluster first
        for k in keys:
            bucket = clusters[k]
            batch.append(bucket[self.rng.randrange(len(bucket))])
            if len(batch) >= max_samples:
                return batch
        # Fill remaining slots evenly
        while len(batch) < max_samples:
            k = self.rng.choice(keys)
            bucket = clusters[k]
            batch.append(bucket[self.rng.randrange(len(bucket))])
        return batch

    def _train_step(
        self, regime_id: int, batch: List[Tuple[List[float], float, int]], steps: int = 3
    ) -> None:
        if not batch:
            return
        x = torch.tensor([b[0] for b in batch], dtype=torch.float32)
        y_r = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        y_s = torch.tensor([b[2] for b in batch], dtype=torch.long)
        gate = self.regime_gates[regime_id]

        active_mask = gate > 0.5
        for _ in range(steps):
            for head, opt in zip(self.heads, self.optimizers):
                opt.zero_grad()
                pred_r, s_logits = head(x, gate)
                loss_r = F.smooth_l1_loss(pred_r / 40.0, y_r / 40.0)
                loss_s = F.cross_entropy(s_logits, y_s)
                loss = loss_r + 0.4 * loss_s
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

    def _store_memory(
        self, regime_id: int, vec: List[float], delta_e: float, next_state: int
    ) -> None:
        key = self._cluster_key(vec)
        clusters = self.regime_clusters[regime_id]
        if key not in clusters:
            clusters[key] = deque(maxlen=self.max_per_cluster)
        clusters[key].append((vec, delta_e, next_state))

    def learn_from_interaction(
        self,
        world: CausalChainWorld,
        tick: int,
        obj_type: int,
        prev_state: int,
        beacon_signal: int,
        true_delta_e: float,
        true_next_state: int,
    ) -> float:
        """Online active-inference learning + memory-verified causal shift switching."""
        vec = world.build_sensory_input(obj_type, prev_state, beacon_signal)
        x = torch.tensor([vec], dtype=torch.float32)

        r_mean_t, _, _, s_pred_t = self.predict_batch(x, self.active_regime)
        pred_r = float(r_mean_t[0].item())
        pred_s = int(s_pred_t[0].item())
        err_r = abs(true_delta_e - pred_r)
        err_s = 1.0 if pred_s != true_next_state else 0.0
        surprise = err_r + 25.0 * err_s
        self.last_surprise = surprise

        if self.enable_circuit_gating:
            contradicts, _ = self._cluster_contradicts(
                self.active_regime, vec, true_delta_e, true_next_state
            )
            if contradicts:
                # 1) Try to RECALL an existing saved regime whose memory or model matches reality!
                best_alt: Optional[int] = None
                best_alt_err = 1e9
                for alt_id in range(len(self.regime_gates)):
                    if alt_id == self.active_regime:
                        continue
                    matches, mem_err = self._cluster_matches(
                        alt_id, vec, true_delta_e, true_next_state
                    )
                    if matches and mem_err < best_alt_err:
                        best_alt_err = mem_err
                        best_alt = alt_id
                    else:
                        alt_r_t, _, _, _ = self.predict_batch(x, alt_id)
                        net_err = abs(true_delta_e - float(alt_r_t[0].item()))
                        if (
                            self.regime_exp_count[alt_id] >= 12
                            and net_err < 32.0
                            and (err_r - net_err) > 25.0
                            and net_err < best_alt_err
                        ):
                            best_alt_err = net_err
                            best_alt = alt_id

                if best_alt is not None:
                    prev_r = self.active_regime
                    self.active_regime = best_alt
                    self.just_switched_tick = tick
                    self.regime_switches.append(
                        RegimeSwitchRecord(
                            tick=tick,
                            event="recall_old_regime",
                            from_regime=prev_r,
                            to_regime=best_alt,
                            surprise=round(surprise, 2),
                            encountered_obj=OBJECT_NAMES[obj_type],
                            season=world.season,
                        )
                    )
                elif len(self.regime_gates) < self.max_regimes:
                    prev_r = self.active_regime
                    new_id = len(self.regime_gates)
                    self.regime_gates.append(self._make_gate(new_id))
                    self.regime_clusters[new_id] = {}
                    self.regime_exp_count[new_id] = 0
                    self.active_regime = new_id
                    self.just_switched_tick = tick
                    self.regime_switches.append(
                        RegimeSwitchRecord(
                            tick=tick,
                            event="spawn_new_regime",
                            from_regime=prev_r,
                            to_regime=new_id,
                            surprise=round(surprise, 2),
                            encountered_obj=OBJECT_NAMES[obj_type],
                            season=world.season,
                        )
                    )

        rid = self.active_regime
        self._store_memory(rid, vec, true_delta_e, true_next_state)
        self.regime_exp_count[rid] += 1

        # Cluster-balanced replay + strong weight on brand-new experience
        batch = self._sample_balanced_batch(rid, max_samples=32)
        batch.append((vec, true_delta_e, true_next_state))
        batch.append((vec, true_delta_e, true_next_state))
        n_steps = 5 if self.regime_exp_count[rid] < 45 else 2
        self._train_step(rid, batch, steps=n_steps)
        return surprise

    def dmn_consolidation_replay(self) -> None:
        """Silent Default-Mode-Network balanced episodic consolidation during safe rest."""
        rid = self.active_regime
        if len(self.regime_clusters[rid]) < 4:
            return
        batch = self._sample_balanced_batch(rid, max_samples=40)
        self._train_step(rid, batch, steps=2)
        self.dmn_replay_count += 1

    def evaluate_signal_grounding(self, world: CausalChainWorld) -> Dict[str, float]:
        """Probe whether the organism genuinely learned arbitrary external signals (SIG_PING vs SIG_WARN)."""
        v_ping = world.build_sensory_input(OBJ_MYSTERY_BOX, STATE_EMPTY, SIG_PING)
        v_warn = world.build_sensory_input(OBJ_MYSTERY_BOX, STATE_EMPTY, SIG_WARN)
        x = torch.tensor([v_ping, v_warn], dtype=torch.float32)
        r_mean, _, _, _ = self.predict_batch(x, self.active_regime)
        pred_ping = float(r_mean[0].item())
        pred_warn = float(r_mean[1].item())
        return {
            "pred_mystery_under_SIG_PING": round(pred_ping, 2),
            "pred_mystery_under_SIG_WARN": round(pred_warn, 2),
            "signal_discrimination_gap": round(pred_ping - pred_warn, 2),
            "grounded_correctly": float(pred_ping > 15.0 and pred_warn < -5.0),
        }

    def circuit_anatomy_report(self) -> Dict[str, object]:
        """Measure neuron overlap and cosine similarity across discovered regimes."""
        n_reg = len(self.regime_gates)
        overlaps: Dict[str, int] = {}
        cosines: Dict[str, float] = {}
        for i in range(n_reg):
            for j in range(i + 1, n_reg):
                gi = self.regime_gates[i]
                gj = self.regime_gates[j]
                top_i = set(torch.nonzero(gi > 0.5).flatten().tolist())
                top_j = set(torch.nonzero(gj > 0.5).flatten().tolist())
                overlaps[f"Regime{i}∩Regime{j}"] = len(top_i & top_j)
                cos = float(F.cosine_similarity(gi.unsqueeze(0), gj.unsqueeze(0)).item())
                cosines[f"Regime{i}·Regime{j}"] = round(cos, 4)
        return {
            "num_discovered_regimes": n_reg,
            "top_k_overlaps": overlaps,
            "circuit_cosines": cosines,
        }


class RandomChainCreature:
    """Null baseline: uniform random walk."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def num_parameters(self) -> int:
        return 0

    def decide(self, world: CausalChainWorld) -> ThoughtDecision:
        return ThoughtDecision(
            action=self.rng.choice([1, 2, 3, 4]),
            plan_type="explore_wander",
            step1_pos=None,
            step1_obj=None,
            imagined_mid_state=None,
            step2_pos=None,
            step2_obj=None,
            expected_efe=0.0,
            expected_reward=0.0,
            epistemic_uncertainty=0.0,
            outgoing_signal="RANDOM",
            thought_text="随机游走",
        )

    def learn_from_interaction(self, *args, **kwargs) -> float:
        return 0.0

    def dmn_consolidation_replay(self) -> None:
        pass
