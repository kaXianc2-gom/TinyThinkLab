"""TinyThinkLab v5.5: 4-Way Scientific Ablation & Grounded Signal Benchmark.

Runs 3 seeds x 3,600 ticks across four strictly controlled organisms:
1. `mental_chain_circuit` (Ours): 2-step mental rollout + disjoint circuit gating
2. `one_step_circuit` (Ablation A): disjoint circuit gating WITHOUT 2-step rollout
3. `naive_chain_mlp` (Ablation B): 2-step mental rollout WITHOUT circuit gating
4. `random` (Null Baseline): uniform random walk

Outputs:
- `experiments/v5_5_chain_benchmark.json`
- `experiments/v5_5_chain_trace.json` (Seed 42 verified highlight trace)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from src.v5.multistep_creature import DeepActiveChainCreature, RandomChainCreature
from src.v5.multistep_world import (
    CausalChainWorld,
    OBJ_MYSTERY_BOX,
    OBJECT_NAMES,
    SIG_PING,
    SIG_WARN,
    SIGNAL_NAMES,
    STATE_NAMES,
)


def _mean_std(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return {"mean": round(m, 4), "std": round(math.sqrt(var), 4)}


def run_single_episode(
    kind: str,
    seed: int,
    total_ticks: int = 3600,
    record_trace: bool = False,
) -> Dict[str, Any]:
    world = CausalChainWorld(size=9, seed=seed, metabolic_cost=1.25, enable_mystery_box=True)

    if kind == "mental_chain_circuit":
        creature = DeepActiveChainCreature(
            seed=seed, allow_multistep_rollout=True, enable_circuit_gating=True
        )
    elif kind == "one_step_circuit":
        creature = DeepActiveChainCreature(
            seed=seed, allow_multistep_rollout=False, enable_circuit_gating=True
        )
    elif kind == "naive_chain_mlp":
        creature = DeepActiveChainCreature(
            seed=seed, allow_multistep_rollout=True, enable_circuit_gating=False
        )
    elif kind == "random":
        creature = RandomChainCreature(seed=seed)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    phase_stats: Dict[str, Dict[str, Any]] = {
        "season_a_init": {"unlock": 0, "shock": 0, "hazard": 0, "charge": 0, "m_safe": 0, "m_trap": 0, "deaths": 0, "energy_sum": 0.0, "ticks": 0},
        "season_b_inverted": {"unlock": 0, "shock": 0, "hazard": 0, "charge": 0, "m_safe": 0, "m_trap": 0, "deaths": 0, "energy_sum": 0.0, "ticks": 0},
        "season_a_return": {"unlock": 0, "shock": 0, "hazard": 0, "charge": 0, "m_safe": 0, "m_trap": 0, "deaths": 0, "energy_sum": 0.0, "ticks": 0},
    }
    return_first_150 = {"unlock": 0, "shock": 0, "deaths": 0}

    signal_probes: Dict[str, Any] = {}
    trace_timeline: List[Dict[str, Any]] = []
    trace_highlights: List[Dict[str, Any]] = []

    for tick in range(1, total_ticks + 1):
        if tick == 1201:
            world.set_season("B")
        elif tick == 2401:
            world.set_season("A")

        if tick <= 1200:
            phase = "season_a_init"
        elif tick <= 2400:
            phase = "season_b_inverted"
        else:
            phase = "season_a_return"

        decision = creature.decide(world)
        res = world.step(decision.action)

        surprise = 0.0
        if res.encountered_obj is not None:
            surprise = creature.learn_from_interaction(
                world=world,
                tick=tick,
                obj_type=res.encountered_obj,
                prev_state=res.prev_internal_state,
                beacon_signal=res.beacon_signal,
                true_delta_e=res.energy_delta,
                true_next_state=res.internal_state,
            )

        # Silent DMN consolidation replay every 18 safe ticks
        if tick % 18 == 0 and res.energy >= 52.0:
            creature.dmn_consolidation_replay()

        # Probe grounded signal understanding at end of each season
        if isinstance(creature, DeepActiveChainCreature) and tick in (1190, 2390, 3590):
            signal_probes[f"tick_{tick}"] = creature.evaluate_signal_grounding(world)

        ps = phase_stats[phase]
        ps["ticks"] += 1
        ps["energy_sum"] += res.energy
        if res.died:
            ps["deaths"] += 1
        if res.encountered_polarity == "unlock":
            ps["unlock"] += 1
        elif res.encountered_polarity == "shock":
            ps["shock"] += 1
        elif res.encountered_polarity == "hazard":
            ps["hazard"] += 1
        elif res.encountered_polarity == "charge":
            ps["charge"] += 1
        elif res.encountered_polarity == "mystery_safe":
            ps["m_safe"] += 1
        elif res.encountered_polarity == "mystery_trap":
            ps["m_trap"] += 1

        if 2401 <= tick <= 2550:
            if res.encountered_polarity == "unlock":
                return_first_150["unlock"] += 1
            elif res.encountered_polarity == "shock":
                return_first_150["shock"] += 1
            if res.died:
                return_first_150["deaths"] += 1

        if record_trace:
            if tick % 12 == 0 or tick in (1, 1200, 1201, 1202, 1205, 2400, 2401, 2402, 2405):
                trace_timeline.append(
                    {
                        "tick": tick,
                        "season": res.season,
                        "energy": round(res.energy, 1),
                        "state": STATE_NAMES[res.internal_state],
                        "regime": getattr(creature, "active_regime", 0),
                        "plan_type": decision.plan_type,
                        "signal": decision.outgoing_signal,
                        "surprise": round(surprise, 1),
                    }
                )
            # Capture highlight frames around birth, Season B inversion, and Season A return
            if (
                (1 <= tick <= 70)
                or (1190 <= tick <= 1265)
                or (2390 <= tick <= 2465)
            ):
                trace_highlights.append(
                    {
                        "tick": tick,
                        "season": res.season,
                        "pos": list(res.pos),
                        "energy": round(res.energy, 1),
                        "state": STATE_NAMES[res.internal_state],
                        "beacon": SIGNAL_NAMES[world.beacon_signal],
                        "regime": getattr(creature, "active_regime", 0),
                        "plan_type": decision.plan_type,
                        "step1_pos": list(decision.step1_pos) if decision.step1_pos else None,
                        "step2_pos": list(decision.step2_pos) if decision.step2_pos else None,
                        "signal": decision.outgoing_signal,
                        "thought": decision.thought_text,
                        "event": res.encountered_polarity,
                        "surprise": round(surprise, 1),
                        "objects": [[r, c, o] for (r, c), o in world.objects.items()],
                    }
                )

    tot_unlock = sum(p["unlock"] for p in phase_stats.values())
    tot_shock = sum(p["shock"] for p in phase_stats.values())
    tot_hazard = sum(p["hazard"] for p in phase_stats.values())
    tot_m_safe = sum(p["m_safe"] for p in phase_stats.values())
    tot_m_trap = sum(p["m_trap"] for p in phase_stats.values())
    tot_deaths = sum(p["deaths"] for p in phase_stats.values())

    vault_prec = tot_unlock / max(1, tot_unlock + tot_shock)
    mystery_prec = tot_m_safe / max(1, tot_m_safe + tot_m_trap)

    phase_summary: Dict[str, Any] = {}
    for pname, ps in phase_stats.items():
        phase_summary[pname] = {
            "unlock": ps["unlock"],
            "shock": ps["shock"],
            "hazard": ps["hazard"],
            "charge": ps["charge"],
            "mystery_safe": ps["m_safe"],
            "mystery_trap": ps["m_trap"],
            "vault_precision": round(ps["unlock"] / max(1, ps["unlock"] + ps["shock"]), 4),
            "mystery_precision": round(ps["m_safe"] / max(1, ps["m_safe"] + ps["m_trap"]), 4),
            "deaths": ps["deaths"],
            "mean_energy": round(ps["energy_sum"] / max(1, ps["ticks"]), 2),
        }

    result: Dict[str, Any] = {
        "kind": kind,
        "seed": seed,
        "params": creature.num_parameters(),
        "total_deaths": tot_deaths,
        "total_unlocks": tot_unlock,
        "total_shocks": tot_shock,
        "total_hazards": tot_hazard,
        "vault_unlock_precision": round(vault_prec, 4),
        "mystery_safe_opens": tot_m_safe,
        "mystery_trap_hits": tot_m_trap,
        "mystery_signal_precision": round(mystery_prec, 4),
        "return_a_first_150": return_first_150,
        "phases": phase_summary,
    }

    if isinstance(creature, DeepActiveChainCreature):
        result["regime_switches"] = [asdict(sw) for sw in creature.regime_switches]
        result["num_regime_switches"] = len(creature.regime_switches)
        result["dmn_replays"] = creature.dmn_replay_count
        result["chain_plan_ratio"] = round(
            creature.chain_plan_ticks / max(1, creature.total_decision_ticks), 4
        )
        result["signal_probes"] = signal_probes
        result["outgoing_signal_counts"] = creature.signal_counts
        result["circuit_anatomy"] = creature.circuit_anatomy_report()

    if record_trace:
        result["_trace"] = {
            "timeline": trace_timeline,
            "highlights": trace_highlights,
            "switches": result.get("regime_switches", []),
        }
    return result


def main() -> None:
    from src.utils.stats_utils import exact_two_sample_tests, summary_stats

    t0 = time.time()
    seeds = [42, 43, 44, 45, 46]
    kinds = ["mental_chain_circuit", "one_step_circuit", "naive_chain_mlp", "random"]
    total_ticks = 3600

    per_seed: Dict[str, List[Dict[str, Any]]] = {k: [] for k in kinds}
    trace_payload: Dict[str, Any] = {}

    for kind in kinds:
        for seed in seeds:
            rec = kind == "mental_chain_circuit" and seed == 42
            res = run_single_episode(kind, seed, total_ticks=total_ticks, record_trace=rec)
            if rec:
                trace_payload = res.pop("_trace")
            per_seed[kind].append(res)
            print(
                f"[{kind:20s} | seed={seed}] deaths={res['total_deaths']:2d} | "
                f"unlocks={res['total_unlocks']:3d} shocks={res['total_shocks']:3d} "
                f"(vault_prec={res['vault_unlock_precision']*100:5.1f}%) | "
                f"mystery={res['mystery_safe_opens']:2d}/{res['mystery_safe_opens']+res['mystery_trap_hits']:2d} "
                f"({res['mystery_signal_precision']*100:5.1f}%) | "
                f"ret150_unlock={res['return_a_first_150']['unlock']:2d} shock={res['return_a_first_150']['shock']:2d}"
            )

    aggregate: Dict[str, Any] = {}
    for kind in kinds:
        runs = per_seed[kind]
        agg = {
            "params": runs[0]["params"],
            "total_deaths": summary_stats([r["total_deaths"] for r in runs]),
            "season_a_return_deaths": summary_stats([r["phases"]["season_a_return"]["deaths"] for r in runs]),
            "total_unlocks": summary_stats([r["total_unlocks"] for r in runs]),
            "vault_unlock_precision": summary_stats([r["vault_unlock_precision"] for r in runs]),
            "season_b_vault_precision": summary_stats([r["phases"]["season_b_inverted"]["vault_precision"] for r in runs]),
            "season_a_return_vault_precision": summary_stats([r["phases"]["season_a_return"]["vault_precision"] for r in runs]),
            "mystery_signal_precision": summary_stats([r["mystery_signal_precision"] for r in runs]),
            "return_a_first150_unlock": summary_stats([r["return_a_first_150"]["unlock"] for r in runs]),
            "return_a_first150_shock": summary_stats([r["return_a_first_150"]["shock"] for r in runs]),
        }
        if "chain_plan_ratio" in runs[0]:
            agg["chain_plan_ratio"] = summary_stats([r["chain_plan_ratio"] for r in runs])
            agg["signal_gap_tick3590"] = summary_stats(
                [r["signal_probes"]["tick_3590"]["signal_discrimination_gap"] for r in runs]
            )
            agg["signal_grounded_rate_tick3590"] = summary_stats(
                [r["signal_probes"]["tick_3590"]["grounded_correctly"] for r in runs]
            )
        aggregate[kind] = agg

    ours = per_seed["mental_chain_circuit"]
    significance = {}
    for base in ("one_step_circuit", "naive_chain_mlp", "random"):
        br = per_seed[base]
        significance[f"mental_chain_circuit_vs_{base}"] = {
            "total_deaths": exact_two_sample_tests([r["total_deaths"] for r in ours], [r["total_deaths"] for r in br]),
            "total_unlocks": exact_two_sample_tests([r["total_unlocks"] for r in ours], [r["total_unlocks"] for r in br]),
            "return_a_first150_unlock": exact_two_sample_tests(
                [r["return_a_first_150"]["unlock"] for r in ours],
                [r["return_a_first_150"]["unlock"] for r in br],
            ),
        }

    elapsed = round(time.time() - t0, 2)
    out = {
        "version": "v5.5",
        "total_ticks": total_ticks,
        "seeds": seeds,
        "elapsed_seconds": elapsed,
        "schedule": {
            "season_a_init": "1..1200 (Cyan->Emerald, Amber->Crimson)",
            "season_b_inverted": "1201..2400 (Amber->Emerald, Cyan->Crimson)",
            "season_a_return": "2401..3600 (Cyan->Emerald, Amber->Crimson)",
            "mystery_signal_law": "SIG_PING -> +44, SIG_WARN -> -24 (zero hardcoded meaning)",
        },
        "aggregate_5seeds": aggregate,
        "significance_tests": significance,
        "per_seed_runs": per_seed,
    }

    exp_dir = Path("experiments")
    exp_dir.mkdir(exist_ok=True)
    (exp_dir / "v5_5_chain_benchmark.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (exp_dir / "v5_5_chain_trace.json").write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False))

    print(f"\nCompleted v5.5 5-seed 4-way benchmark in {elapsed:.2f}s.")
    for k in kinds:
        a = aggregate[k]
        print(
            f"{k:22s} | deaths={a['total_deaths']['mean']:5.2f}±{a['total_deaths']['std']:4.2f} | "
            f"unlocks={a['total_unlocks']['mean']:5.1f} | "
            f"vault_prec={a['vault_unlock_precision']['mean']*100:5.1f}% | "
            f"ret150={a['return_a_first150_unlock']['mean']:4.1f}U/{a['return_a_first150_shock']['mean']:4.1f}S"
        )
    print("SIGNIFICANCE (exact permutation p):")
    for k, s in significance.items():
        print(f"  {k}: deaths p={s['total_deaths']['p_permutation_exact']}, ret150_unlock p={s['return_a_first150_unlock']['p_permutation_exact']}")


if __name__ == "__main__":
    main()
