"""Step 3: 3-Seed Controlled Shifting-World Survival & Epistemic Calibration Benchmark (v5.0).

Runs a 3,600-tick continuous life cycle with ZERO external LLM and ZERO SFT labels:
  - Phase 1 (ticks 1..1200):    Season A (Law 0) — blank-slate discovery + Novel Object at tick 800
  - Phase 2 (ticks 1201..2400): Season B (Law 1) — UNANNOUNCED full causal law inversion!
  - Phase 3 (ticks 2401..3600): Season A (Law 0) — UNANNOUNCED return to test zero-forgetting recall!

Compares 3 organisms under identical world seeds (42, 43, 44):
  1. Ours: ActiveInferenceCircuitCreature (~2.5K trainable circuit params, zero LLM)
  2. Baseline: NaiveOnlineMLPCreature (online SGD, NO circuit gating)
  3. Control: RandomCreature
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.utils.stats_utils import exact_two_sample_tests, summary_stats
from src.v5.causal_creature import (
    ActiveInferenceCircuitCreature,
    NaiveOnlineMLPCreature,
    RandomCreature,
)
from src.v5.causal_world import (
    EMPTY,
    HomeostaticCausalWorld,
    OBJ_BLUE_SQUARE,
    OBJ_GREEN_TRIANGLE,
    OBJ_PURPLE_STAR,
    OBJ_RED_CIRCLE,
    OBJ_YELLOW_DIAMOND,
    OBJECT_SENSORY_FEATURES,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "experiments" / "v5_life_benchmark.json"
TRACE_PATH = ROOT / "experiments" / "v5_creature_trace.json"

TOTAL_TICKS = 3600
SHIFT_B_TICK = 1200
RETURN_A_TICK = 2400
NOVEL_TICK = 800


def _phase_name(tick: int) -> str:
    if tick <= SHIFT_B_TICK:
        return "season_a_init"
    if tick <= RETURN_A_TICK:
        return "season_b_inverted"
    return "season_a_return"


def run_single_organism(kind: str, seed: int, record_trace: bool = False) -> Dict[str, object]:
    world = HomeostaticCausalWorld(size=9, num_objects=20, metabolic_cost=1.4, seed=seed)
    if kind == "active_circuit":
        agent = ActiveInferenceCircuitCreature(seed=seed, max_regimes=4, hidden_dim=64)
    elif kind == "ensemble_no_gate":
        # Strictly capacity-matched (3,135 total params >= 2,892) same K=3 ensemble, curiosity & DMN, NO circuit gating
        agent = ActiveInferenceCircuitCreature(seed=seed, max_regimes=1, hidden_dim=116)
    elif kind == "naive_mlp_matched":
        # Capacity-matched single shared MLP (2,897 trainable params)
        agent = NaiveOnlineMLPCreature(seed=seed, hidden_dim=362)
    elif kind == "naive_mlp":
        agent = NaiveOnlineMLPCreature(seed=seed, hidden_dim=64)
    else:
        agent = RandomCreature(seed=seed)

    phase_stats = {
        p: {"food": 0, "poison": 0, "deaths": 0, "energy_sum": 0.0, "ticks": 0}
        for p in ("season_a_init", "season_b_inverted", "season_a_return")
    }
    recovery_window = {"first_150_food": 0, "first_150_poison": 0, "first_150_deaths": 0}
    epistemic_probe: Dict[str, object] = {}
    timeline = []
    replay_frames = []
    key_events = []

    is_active_type = kind in ("active_circuit", "ensemble_no_gate")
    is_mlp_type = kind in ("naive_mlp", "naive_mlp_matched")

    for tick in range(1, TOTAL_TICKS + 1):
        # Unannounced world events!
        if tick == NOVEL_TICK:
            if kind == "active_circuit":
                known_stds = [
                    agent.evaluate_sensory(OBJECT_SENSORY_FEATURES[o])[1]
                    for o in (OBJ_RED_CIRCLE, OBJ_BLUE_SQUARE, OBJ_GREEN_TRIANGLE, OBJ_YELLOW_DIAMOND)
                ]
                novel_mean, novel_std = agent.evaluate_sensory(OBJECT_SENSORY_FEATURES[OBJ_PURPLE_STAR])
                efe_when_full = novel_mean + agent.curiosity_beta(80.0) * novel_std
                efe_when_starving = novel_mean + agent.curiosity_beta(25.0) * novel_std
                epistemic_probe = {
                    "known_mean_uncertainty_std": round(float(np.mean(known_stds)), 3),
                    "novel_uncertainty_std": round(novel_std, 3),
                    "uncertainty_ratio_novel_vs_known": round(novel_std / max(1e-4, float(np.mean(known_stds))), 2),
                    "novel_efe_when_safe_energy80": round(efe_when_full, 2),
                    "novel_efe_when_starving_energy25": round(efe_when_starving, 2),
                }
            world.enable_novel_object(True)
            if record_trace:
                key_events.append({"tick": tick, "event": "未知紫星体首次降临沙盒"})

        elif tick == SHIFT_B_TICK + 1:
            world.set_law(1)
            if record_trace:
                key_events.append({"tick": tick, "event": "世界法则突发反转！(红绿变剧毒，蓝黄变食物)"})
        elif tick == RETURN_A_TICK + 1:
            world.set_law(0)
            if record_trace:
                key_events.append({"tick": tick, "event": "世界法则回归初始规律！(检验零遗忘瞬时唤醒)"})

        action, plan_info = agent.choose_action(world)
        outcome = world.step(action)

        learn_info: Dict[str, object] = {}
        if is_active_type:
            learn_info = agent.observe_and_learn(
                sensory_vec=outcome.sensory_vec,
                actual_delta=outcome.energy_delta,
                encountered_obj=outcome.encountered_obj,
                energy_after=outcome.energy_after,
                tick=tick,
            )
            if record_trace and learn_info.get("switched"):
                tag = "自主开辟全新电路" if learn_info.get("spawned") else "瞬时唤醒旧规律电路"
                key_events.append({
                    "tick": tick,
                    "event": f"{tag} -> Regime {learn_info['active_regime']} (预测误差={learn_info['surprise']})",
                })
        elif is_mlp_type:
            agent.observe_and_learn(
                sensory_vec=outcome.sensory_vec,
                actual_delta=outcome.energy_delta,
                encountered_obj=outcome.encountered_obj,
                tick=tick,
            )

        p = _phase_name(tick)
        st = phase_stats[p]
        st["ticks"] += 1
        st["energy_sum"] += outcome.energy_after
        if outcome.energy_delta > 0:
            st["food"] += 1
        elif outcome.energy_delta < 0:
            st["poison"] += 1
        if outcome.died:
            st["deaths"] += 1

        # Recovery window right after Season A returns (ticks 2401..2550)
        if RETURN_A_TICK < tick <= RETURN_A_TICK + 150:
            if outcome.energy_delta > 0:
                recovery_window["first_150_food"] += 1
            elif outcome.energy_delta < 0:
                recovery_window["first_150_poison"] += 1
            if outcome.died:
                recovery_window["first_150_deaths"] += 1

        if record_trace:
            if tick % 12 == 0 or learn_info.get("switched") or tick in (1, NOVEL_TICK, SHIFT_B_TICK + 1, RETURN_A_TICK + 1):
                timeline.append({
                    "t": tick,
                    "law": outcome.law_id,
                    "e": outcome.energy_after,
                    "s": learn_info.get("surprise", 0.0),
                    "r": learn_info.get("active_regime", 0),
                    "m": learn_info.get("mood", ""),
                })
            # Record detailed grid playback frames around 4 dramatic moments (total ~240 frames)
            in_highlight = (
                (1 <= tick <= 60)
                or (NOVEL_TICK - 5 <= tick <= NOVEL_TICK + 45)
                or (SHIFT_B_TICK - 5 <= tick <= SHIFT_B_TICK + 65)
                or (RETURN_A_TICK - 5 <= tick <= RETURN_A_TICK + 55)
            )
            if in_highlight:
                replay_frames.append({
                    "t": tick,
                    "law": outcome.law_id,
                    "pos": list(outcome.pos),
                    "grid": world.snapshot_grid(),
                    "e": outcome.energy_after,
                    "obj": outcome.encountered_obj,
                    "delta": outcome.energy_delta,
                    "r": learn_info.get("active_regime", 0),
                    "nr": learn_info.get("num_regimes", 1),
                    "s": learn_info.get("surprise", 0.0),
                    "u": plan_info.get("max_seen_uncert", 0.0),
                    "m": learn_info.get("mood", ""),
                    "plan": getattr(agent, "last_imagined_plan", ""),
                    "sw": bool(learn_info.get("switched", False)),
                })

    summary_phases = {}
    for p, st in phase_stats.items():
        tot_enc = st["food"] + st["poison"]
        summary_phases[p] = {
            "food": st["food"],
            "poison": st["poison"],
            "food_precision": round(st["food"] / max(1, tot_enc), 4),
            "deaths": st["deaths"],
            "mean_energy": round(st["energy_sum"] / max(1, st["ticks"]), 2),
        }

    total_food = sum(st["food"] for st in phase_stats.values())
    total_poison = sum(st["poison"] for st in phase_stats.values())
    out = {
        "kind": kind,
        "seed": seed,
        "params": agent.count_params() if hasattr(agent, "count_params") else 0,
        "trainable_params": agent.count_trainable_params()
        if hasattr(agent, "count_trainable_params")
        else (agent.count_params() if hasattr(agent, "count_params") else 0),
        "total_deaths": world.deaths,
        "total_food": total_food,
        "total_poison": total_poison,
        "overall_food_precision": round(total_food / max(1, total_food + total_poison), 4),
        "phases": summary_phases,
        "return_a_first_150_recovery": recovery_window,
    }
    if is_active_type:
        out["regime_switches"] = agent.regime_switches
        out["dmn_replays"] = agent.dmn_replays
    if kind == "active_circuit":
        out["epistemic_probe"] = epistemic_probe
        out["circuit_anatomy"] = agent.inspect_discovered_circuits(top_k=12)
    if record_trace:
        out["_trace"] = {
            "timeline": timeline,
            "replay_frames": replay_frames,
            "key_events": key_events,
        }
    return out


def aggregate(runs: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "params": runs[0]["params"],
        "trainable_params": runs[0]["trainable_params"],
        "total_deaths": summary_stats([r["total_deaths"] for r in runs]),
        "overall_food_precision": summary_stats([r["overall_food_precision"] for r in runs]),
        "season_a_init_precision": summary_stats([r["phases"]["season_a_init"]["food_precision"] for r in runs]),
        "season_b_inverted_precision": summary_stats([r["phases"]["season_b_inverted"]["food_precision"] for r in runs]),
        "season_a_return_precision": summary_stats([r["phases"]["season_a_return"]["food_precision"] for r in runs]),
        "season_a_return_deaths": summary_stats([r["phases"]["season_a_return"]["deaths"] for r in runs]),
        "return_a_first150_poison": summary_stats([r["return_a_first_150_recovery"]["first_150_poison"] for r in runs]),
        "return_a_first150_food": summary_stats([r["return_a_first_150_recovery"]["first_150_food"] for r in runs]),
        "mean_energy_return_a": summary_stats([r["phases"]["season_a_return"]["mean_energy"] for r in runs]),
    }


def main() -> None:
    t0 = time.time()
    seeds = [42, 43, 44, 45, 46]
    kinds = ["active_circuit", "ensemble_no_gate", "naive_mlp_matched", "random"]
    all_runs: Dict[str, List[Dict[str, object]]] = {k: [] for k in kinds}
    trace_payload = None

    for kind in kinds:
        for seed in seeds:
            rec = (kind == "active_circuit" and seed == 42)
            res = run_single_organism(kind, seed=seed, record_trace=rec)
            if rec:
                trace_payload = res.pop("_trace")
                trace_payload["summary"] = res
            all_runs[kind].append(res)

    ours = all_runs["active_circuit"]
    significance = {}
    for base in ("ensemble_no_gate", "naive_mlp_matched", "random"):
        br = all_runs[base]
        significance[f"active_circuit_vs_{base}"] = {
            "total_deaths": exact_two_sample_tests([r["total_deaths"] for r in ours], [r["total_deaths"] for r in br]),
            "season_a_return_deaths": exact_two_sample_tests(
                [r["phases"]["season_a_return"]["deaths"] for r in ours],
                [r["phases"]["season_a_return"]["deaths"] for r in br],
            ),
            "return_a_first150_poison": exact_two_sample_tests(
                [r["return_a_first_150_recovery"]["first_150_poison"] for r in ours],
                [r["return_a_first_150_recovery"]["first_150_poison"] for r in br],
            ),
        }

    summary = {
        "total_ticks": TOTAL_TICKS,
        "seeds": seeds,
        "schedule": {
            "season_a_init": f"1..{SHIFT_B_TICK}",
            "novel_object_tick": NOVEL_TICK,
            "season_b_inverted": f"{SHIFT_B_TICK+1}..{RETURN_A_TICK}",
            "season_a_return": f"{RETURN_A_TICK+1}..{TOTAL_TICKS}",
        },
        "elapsed_seconds": round(time.time() - t0, 2),
        "aggregate_5seeds": {k: aggregate(all_runs[k]) for k in kinds},
        "significance_tests": significance,
        "per_seed_runs": all_runs,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if trace_payload is not None:
        TRACE_PATH.write_text(json.dumps(trace_payload, ensure_ascii=False), encoding="utf-8")

    print(f"\n[v5.0 Benchmark] Completed 5-seed x 3,600-tick life cycle in {summary['elapsed_seconds']}s!")
    for k in kinds:
        ag = summary["aggregate_5seeds"][k]
        print(
            f"  {k:18s} (params={ag['params']:4d}) | Deaths={ag['total_deaths']['mean']:4.1f}±{ag['total_deaths']['std']:4.1f} | "
            f"OverallPrec={ag['overall_food_precision']['mean']*100:5.1f}% | "
            f"ReturnA_Deaths={ag['season_a_return_deaths']['mean']:4.1f} | "
            f"ReturnA_150t_Poison={ag['return_a_first150_poison']['mean']:4.1f}"
        )
    print("SIGNIFICANCE (exact permutation p):")
    for k, s in significance.items():
        print(f"  {k}: deaths p={s['total_deaths']['p_permutation_exact']}, ret150_poison p={s['return_a_first150_poison']['p_permutation_exact']}")


if __name__ == "__main__":
    main()
