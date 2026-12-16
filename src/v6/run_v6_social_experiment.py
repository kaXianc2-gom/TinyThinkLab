"""TinyThinkLab v6.0: 3-Way Dual-Organism Emergent Communication & Circuit Ablation Benchmark.

Compares three controlled dual-organism conditions across 4 seeds x 2,400 ticks:
1. `emergent_comms_circuit` (Ours): Zero-dictionary vocal organs + disjoint circuit gating
2. `muted_solo_circuit` (Ablation A): Disjoint circuit gating WITHOUT communication (muted)
3. `emergent_comms_no_gate` (Ablation B): Emergent vocal organs WITHOUT circuit gating

Measures:
- Combined survival deaths & Season A return recovery
- Blind-pod precision (requires listening to partner's invented symbol!)
- Shannon Mutual Information I(TrueSafe ; EmittedSymbol) in bits [0, 1]
- Spontaneously invented dictionary per seed (proving opposite-convention symmetry breaking!)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from src.v6.social_creatures import SocialActiveOrganism
from src.v6.social_world import DualSocialWorld, OBJ_POD_FOR_A, OBJ_POD_FOR_B


def _mean_std(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return {"mean": round(m, 4), "std": round(math.sqrt(var), 4)}


def _mutual_information_bits(pairs: List[Tuple[int, int]]) -> float:
    """Compute Shannon mutual information I(X; Y) in bits for binary pairs."""
    if not pairs:
        return 0.0
    n = float(len(pairs))
    joint = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    px = {0: 0, 1: 0}
    py = {0: 0, 1: 0}
    for x, y in pairs:
        joint[(x, y)] += 1
        px[x] += 1
        py[y] += 1
    mi = 0.0
    for (x, y), c in joint.items():
        if c == 0:
            continue
        pxy = c / n
        mi += pxy * math.log2(pxy / ((px[x] / n) * (py[y] / n)))
    return max(0.0, round(mi, 4))


def run_social_episode(
    kind: str,
    seed: int,
    total_ticks: int = 2400,
) -> Dict[str, Any]:
    world = DualSocialWorld(size=9, seed=seed, metabolic_cost=1.65)
    enable_comms = kind != "muted_solo_circuit"
    enable_gating = kind != "emergent_comms_no_gate"

    agents = [
        SocialActiveOrganism(
            agent_id=0,
            seed=seed,
            enable_circuit_gating=enable_gating,
            enable_comms=enable_comms,
        ),
        SocialActiveOrganism(
            agent_id=1,
            seed=seed,
            enable_circuit_gating=enable_gating,
            enable_comms=enable_comms,
        ),
    ]

    phases: Dict[str, Dict[str, int]] = {
        "season_a_init": {"orb_food": 0, "orb_poison": 0, "pod_safe": 0, "pod_toxic": 0, "deaths": 0},
        "season_b_inverted": {"orb_food": 0, "orb_poison": 0, "pod_safe": 0, "pod_toxic": 0, "deaths": 0},
        "season_a_return": {"orb_food": 0, "orb_poison": 0, "pod_safe": 0, "pod_toxic": 0, "deaths": 0},
    }
    return_first_150 = {"safe": 0, "poison": 0, "deaths": 0}
    mi_samples_01: Dict[str, List[Tuple[int, int]]] = {
        "season_a_late": [],
        "season_b_late": [],
        "season_a_return_late": [],
    }
    mi_samples_10: Dict[str, List[Tuple[int, int]]] = {
        "season_a_late": [],
        "season_b_late": [],
        "season_a_return_late": [],
    }
    dictionaries_snapshot: Dict[str, Any] = {}

    for tick in range(1, total_ticks + 1):
        if tick == 801:
            world.set_season("B")
        elif tick == 1601:
            world.set_season("A")

        if tick <= 800:
            phase = "season_a_init"
        elif tick <= 1600:
            phase = "season_b_inverted"
        else:
            phase = "season_a_return"

        # 1) Each peer privately observes partner's pod aura and emits a raw binary symbol {0, 1}
        aura_b = world.pod_b_aura
        aura_a = world.pod_a_aura
        msg_0_to_1 = agents[0].emit_symbol(aura_b, explore=True)
        msg_1_to_0 = agents[1].emit_symbol(aura_a, explore=True)

        # Record per-channel (true_safe, emitted_msg) for Shannon Mutual Information calculation
        safe_b = 1 if world.aura_is_safe(aura_b) else 0
        safe_a = 1 if world.aura_is_safe(aura_a) else 0
        if 401 <= tick <= 800:
            mi_samples_01["season_a_late"].append((safe_b, msg_0_to_1))
            mi_samples_10["season_a_late"].append((safe_a, msg_1_to_0))
        elif 1201 <= tick <= 1600:
            mi_samples_01["season_b_late"].append((safe_b, msg_0_to_1))
            mi_samples_10["season_b_late"].append((safe_a, msg_1_to_0))
        elif 2001 <= tick <= 2400:
            mi_samples_01["season_a_return_late"].append((safe_b, msg_0_to_1))
            mi_samples_10["season_a_return_late"].append((safe_a, msg_1_to_0))

        # 2) Both peers decide independently using only visible objects + partner's raw symbol
        dec0 = agents[0].decide(world, partner_msg=msg_1_to_0)
        dec1 = agents[1].decide(world, partner_msg=msg_0_to_1)

        # 3) Step world simultaneously
        out0, out1 = world.step((dec0.action, dec1.action), (msg_0_to_1, msg_1_to_0))

        # 4) Online world learning + direct social empathy feedback on pod consumption
        for aid, out, partner_aura, partner_sent in (
            (0, out0, aura_a, msg_1_to_0),
            (1, out1, aura_b, msg_0_to_1),
        ):
            ps = phases[phase]
            if out.died:
                ps["deaths"] += 1
            if out.polarity is not None:
                ps[out.polarity] += 1

            if 1601 <= tick <= 1750:
                if out.died:
                    return_first_150["deaths"] += 1
                if out.polarity in ("orb_food", "pod_safe"):
                    return_first_150["safe"] += 1
                elif out.polarity in ("orb_poison", "pod_toxic"):
                    return_first_150["poison"] += 1

            if out.encountered_obj is not None:
                agents[aid].learn_world(
                    world=world,
                    tick=tick,
                    obj_type=out.encountered_obj,
                    partner_msg=out.partner_msg_heard,
                    true_delta_e=out.energy_delta,
                )
                # Social empathy feedback to the partner who signaled this pod!
                if out.polarity == "pod_safe":
                    agents[1 - aid].update_vocal_from_social_outcome(partner_aura, partner_sent, 1.0)
                elif out.polarity == "pod_toxic":
                    agents[1 - aid].update_vocal_from_social_outcome(partner_aura, partner_sent, -1.25)

        if tick % 18 == 0:
            for aid in (0, 1):
                if world.energies[aid] >= 52.0:
                    agents[aid].dmn_replay()

        if tick in (795, 1595, 2395):
            snap: Dict[str, Any] = {"season": world.season}
            for sender_id in (0, 1):
                listener_id = 1 - sender_id
                if not enable_comms:
                    snap[f"A{sender_id}_to_A{listener_id}"] = {
                        "convention": "MUTED",
                        "distinct_symbols": False,
                    }
                    continue
                vp = agents[sender_id].vocal_probabilities()
                safe_aura = 0 if world.season == "A" else 1
                toxic_aura = 1 - safe_aura
                p_safe = vp[f"aura_{safe_aura}_probs"]
                p_toxic = vp[f"aura_{toxic_aura}_probs"]
                sym_safe = 0 if p_safe[0] >= p_safe[1] else 1
                sym_toxic = 0 if p_toxic[0] >= p_toxic[1] else 1
                pod_type = OBJ_POD_FOR_B if sender_id == 0 else OBJ_POD_FOR_A
                x0 = torch.tensor([world.build_sensory_input(listener_id, pod_type, 0)], dtype=torch.float32)
                x1 = torch.tensor([world.build_sensory_input(listener_id, pod_type, 1)], dtype=torch.float32)
                r0 = float(agents[listener_id].predict_batch(x0)[0][0].item())
                r1 = float(agents[listener_id].predict_batch(x1)[0][0].item())
                snap[f"A{sender_id}_to_A{listener_id}"] = {
                    "safe_symbol": sym_safe,
                    "toxic_symbol": sym_toxic,
                    "safe_prob": round(max(p_safe), 3),
                    "toxic_prob": round(max(p_toxic), 3),
                    "distinct_symbols": sym_safe != sym_toxic,
                    "listener_pred_sym0": round(r0, 1),
                    "listener_pred_sym1": round(r1, 1),
                    "convention": f"Sym{sym_safe}=SAFE / Sym{sym_toxic}=TOXIC" if sym_safe != sym_toxic else "COLLAPSED",
                }
            dictionaries_snapshot[f"tick_{tick}"] = snap

    tot_deaths = sum(p["deaths"] for p in phases.values())
    tot_pod_safe = sum(p["pod_safe"] for p in phases.values())
    tot_pod_toxic = sum(p["pod_toxic"] for p in phases.values())
    tot_orb_food = sum(p["orb_food"] for p in phases.values())
    tot_orb_poison = sum(p["orb_poison"] for p in phases.values())
    pod_prec = tot_pod_safe / max(1, tot_pod_safe + tot_pod_toxic)
    orb_prec = tot_orb_food / max(1, tot_orb_food + tot_orb_poison)
    ret_pod_safe = phases["season_a_return"]["pod_safe"]
    ret_pod_toxic = phases["season_a_return"]["pod_toxic"]
    ret_pod_prec = ret_pod_safe / max(1, ret_pod_safe + ret_pod_toxic)

    mi_report = {}
    for k in mi_samples_01:
        mi01 = _mutual_information_bits(mi_samples_01[k])
        mi10 = _mutual_information_bits(mi_samples_10[k])
        mi_report[k] = {"A0_to_A1": mi01, "A1_to_A0": mi10, "mean": round(0.5 * (mi01 + mi10), 4)}
    mean_mi = round(sum(v["mean"] for v in mi_report.values()) / len(mi_report), 4)

    return {
        "kind": kind,
        "seed": seed,
        "params_per_agent": agents[0].num_parameters(),
        "combined_deaths": tot_deaths,
        "return_deaths": phases["season_a_return"]["deaths"],
        "pod_safe_eats": tot_pod_safe,
        "pod_toxic_hits": tot_pod_toxic,
        "pod_precision": round(pod_prec, 4),
        "return_pod_precision": round(ret_pod_prec, 4),
        "orb_precision": round(orb_prec, 4),
        "return_first_150": return_first_150,
        "mutual_information_bits": mi_report,
        "mean_mi_bits": mean_mi,
        "dictionaries": dictionaries_snapshot,
        "agent0_switches": agents[0].regime_switches,
        "agent1_switches": agents[1].regime_switches,
        "phases": phases,
    }


def main() -> None:
    from src.utils.stats_utils import exact_two_sample_tests, summary_stats

    t0 = time.time()
    seeds = [42, 43, 44, 45, 46]
    kinds = ["emergent_comms_circuit", "muted_solo_circuit", "emergent_comms_no_gate"]

    per_seed: Dict[str, List[Dict[str, Any]]] = {k: [] for k in kinds}
    for kind in kinds:
        for seed in seeds:
            res = run_social_episode(kind, seed, total_ticks=2400)
            per_seed[kind].append(res)
            d795 = res["dictionaries"]["tick_795"]
            conv0 = d795["A0_to_A1"]["convention"]
            conv1 = d795["A1_to_A0"]["convention"]
            print(
                f"[{kind:23s} | seed={seed}] deaths={res['combined_deaths']:2d} (ret={res['return_deaths']:2d}) | "
                f"pod={res['pod_safe_eats']:3d}/{res['pod_safe_eats']+res['pod_toxic_hits']:3d} "
                f"({res['pod_precision']*100:5.1f}%, ret={res['return_pod_precision']*100:5.1f}%) | "
                f"MI={res['mean_mi_bits']:.3f} bits | ret150={res['return_first_150']['safe']:2d}S/{res['return_first_150']['poison']:2d}P | "
                f"dict=[{conv0} ; {conv1}]"
            )

    aggregate: Dict[str, Any] = {}
    for kind in kinds:
        runs = per_seed[kind]
        aggregate[kind] = {
            "params_per_agent": runs[0]["params_per_agent"],
            "combined_deaths": summary_stats([r["combined_deaths"] for r in runs]),
            "return_deaths": summary_stats([r["return_deaths"] for r in runs]),
            "pod_safe_eats": summary_stats([r["pod_safe_eats"] for r in runs]),
            "pod_precision": summary_stats([r["pod_precision"] for r in runs]),
            "return_pod_precision": summary_stats([r["return_pod_precision"] for r in runs]),
            "orb_precision": summary_stats([r["orb_precision"] for r in runs]),
            "mean_mi_bits": summary_stats([r["mean_mi_bits"] for r in runs]),
            "return_first150_safe": summary_stats([r["return_first_150"]["safe"] for r in runs]),
            "return_first150_poison": summary_stats([r["return_first_150"]["poison"] for r in runs]),
        }

    ours = per_seed["emergent_comms_circuit"]
    significance = {}
    for base in ("muted_solo_circuit", "emergent_comms_no_gate"):
        br = per_seed[base]
        significance[f"emergent_comms_circuit_vs_{base}"] = {
            "combined_deaths": exact_two_sample_tests([r["combined_deaths"] for r in ours], [r["combined_deaths"] for r in br]),
            "pod_precision": exact_two_sample_tests([r["pod_precision"] for r in ours], [r["pod_precision"] for r in br]),
            "return_first150_poison": exact_two_sample_tests(
                [r["return_first_150"]["poison"] for r in ours],
                [r["return_first_150"]["poison"] for r in br],
            ),
        }

    elapsed = round(time.time() - t0, 2)
    out = {
        "version": "v6.0",
        "total_ticks": 2400,
        "seeds": seeds,
        "elapsed_seconds": elapsed,
        "aggregate_5seeds": aggregate,
        "significance_tests": significance,
        "per_seed_runs": per_seed,
    }
    exp_dir = Path("experiments")
    exp_dir.mkdir(exist_ok=True)
    (exp_dir / "v6_social_benchmark.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"\nCompleted v6.0 5-seed 3-way social benchmark in {elapsed:.2f}s.")
    for k in kinds:
        a = aggregate[k]
        print(
            f"{k:23s} | deaths={a['combined_deaths']['mean']:5.2f}±{a['combined_deaths']['std']:4.2f} "
            f"(ret={a['return_deaths']['mean']:4.2f}) | pod_prec={a['pod_precision']['mean']*100:5.1f}% | "
            f"MI={a['mean_mi_bits']['mean']:.3f} bits | ret150={a['return_first150_safe']['mean']:4.1f}S/{a['return_first150_poison']['mean']:4.1f}P"
        )
    print("SIGNIFICANCE (exact permutation p):")
    for k, s in significance.items():
        print(f"  {k}: deaths p={s['combined_deaths']['p_permutation_exact']}, pod_prec p={s['pod_precision']['p_permutation_exact']}, ret150_poison p={s['return_first150_poison']['p_permutation_exact']}")


if __name__ == "__main__":
    main()
