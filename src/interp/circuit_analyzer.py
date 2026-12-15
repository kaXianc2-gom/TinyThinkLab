"""Stage 3: White-box circuit discovery, causal ablation, and thought-transplant engine.

Core mechanistic interpretability analyses for TinyLoopedThinker:
1. Attention head functional profiling (exact rule-slot lookup attention vs mode/self attention)
   + exhaustive 2^H head subset causal ablation (finding the exact minimal head circuit).
2. MLP neuron gradient*activation attribution + single-neuron mean-ablation scan
   + Top-K sufficiency & necessity curves vs random-K baselines.
3. Counterfactual Thought Transplant (Activation Patching):
   Surgically transplant either the core Lookup Head output or latent state at step t_patch
   from Problem A into Problem B, and verify whether steps t_patch+1..K follow the exact
   counterfactual trajectory under Problem B's rule table.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.whitebox_thinker import CircuitIntervention, TinyLoopedThinker
from src.tasks.pointer_chasing import (
    RULE_MODE_STANDARD,
    PointerChasingDataset,
    apply_rule_step,
)


@torch.no_grad()
def collect_mean_baselines(
    model: TinyLoopedThinker,
    dataset: PointerChasingDataset,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Compute mean head outputs [H, L, d_head] and mean MLP hidden [d_ff] for mean ablation."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    head_sum: torch.Tensor | None = None
    mlp_sum: torch.Tensor | None = None
    count = 0

    for batch in loader:
        out = model(
            batch["table"],
            batch["start"],
            num_steps=batch["hops"],
            mode=batch["mode"],
            record_trace=True,
        )
        for tr in out.traces:
            # head_outputs: [B, H, L, Dh], mlp_hidden: [B, L, d_ff]
            h_batch = tr.head_outputs.sum(dim=0)                # [H, L, Dh]
            m_batch = tr.mlp_hidden.mean(dim=1).sum(dim=0)      # [d_ff]
            head_sum = h_batch if head_sum is None else head_sum + h_batch
            mlp_sum = m_batch if mlp_sum is None else mlp_sum + m_batch
            count += int(tr.head_outputs.shape[0])

    assert head_sum is not None and mlp_sum is not None and count > 0
    return {
        "head_mean": head_sum / count,      # [H, L, d_head]
        "neuron_mean": mlp_sum / count,     # [d_ff]
    }


@torch.no_grad()
def eval_accuracy_with_intervention(
    model: TinyLoopedThinker,
    dataset: PointerChasingDataset,
    intervention: CircuitIntervention | None = None,
    batch_size: int = 256,
) -> dict[str, float]:
    """Return accuracy and average correct-class logit margin under an optional intervention."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    correct = 0
    total = 0
    margin_sum = 0.0
    loss_sum = 0.0

    for batch in loader:
        out = model(
            batch["table"],
            batch["start"],
            num_steps=batch["hops"],
            mode=batch["mode"],
            intervention=intervention,
        )
        logits = out.final_logits
        target = batch["target"]
        bsz = int(target.numel())

        preds = logits.argmax(dim=-1)
        correct += int((preds == target).sum().item())
        total += bsz
        loss_sum += float(F.cross_entropy(logits, target, reduction="sum").item())

        true_logits = logits[torch.arange(bsz), target]
        mean_logits = logits.mean(dim=-1)
        margin_sum += float((true_logits - mean_logits).sum().item())

    return {
        "accuracy": round(correct / max(total, 1), 4),
        "logit_margin": round(margin_sum / max(total, 1), 4),
        "loss": round(loss_sum / max(total, 1), 4),
    }


@torch.no_grad()
def analyze_attention_heads(
    model: TinyLoopedThinker,
    dataset: PointerChasingDataset,
    baselines: dict[str, torch.Tensor],
    batch_size: int = 256,
) -> dict[str, Any]:
    """Profile each attention head's lookup behavior and test all 2^H head subsets."""
    model.eval()
    n_heads = model.n_heads
    v = model.num_nodes
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    lookup_sum = np.zeros(n_heads, dtype=np.float64)
    mode_sum = np.zeros(n_heads, dtype=np.float64)
    self_sum = np.zeros(n_heads, dtype=np.float64)
    entropy_sum = np.zeros(n_heads, dtype=np.float64)
    step_events = 0

    for batch in loader:
        out = model(
            batch["table"],
            batch["start"],
            num_steps=batch["hops"],
            mode=batch["mode"],
            record_trace=True,
        )
        hops = batch["hops"]
        traj = batch["trajectory"]  # [B, max_hops + 1], col t-1 is current state before step t
        bsz = int(hops.shape[0])

        for tr in out.traces:
            t = tr.step
            # Valid samples that are actively thinking at step t
            active_mask = hops >= t
            if not bool(active_mask.any()):
                continue
            # [STATE] token is at query index -1 (position V+1)
            # attn_state: [B_active, H, V+2]
            attn_state = tr.attn_probs[active_mask, :, -1, :]
            cur_states = traj[active_mask, t - 1]  # [B_active]
            n_act = int(cur_states.shape[0])

            # Gather attention weight placed on exact rule slot `cur_state`
            idx = cur_states.view(n_act, 1, 1).expand(n_act, n_heads, 1)
            exact_slot_attn = attn_state.gather(dim=-1, index=idx).squeeze(-1)  # [B_active, H]

            lookup_sum += exact_slot_attn.sum(dim=0).numpy()
            mode_sum += attn_state[:, :, v].sum(dim=0).numpy()
            self_sum += attn_state[:, :, v + 1].sum(dim=0).numpy()

            ent = -(attn_state * attn_state.clamp_min(1e-9).log()).sum(dim=-1)  # [B_active, H]
            entropy_sum += ent.sum(dim=0).numpy()
            step_events += n_act

    clean = eval_accuracy_with_intervention(model, dataset, intervention=None)

    head_profiles: list[dict[str, Any]] = []
    for h in range(n_heads):
        iv_mean = CircuitIntervention(ablate_heads={h}, head_fill=baselines["head_mean"])
        iv_zero = CircuitIntervention(ablate_heads={h})
        res_mean = eval_accuracy_with_intervention(model, dataset, iv_mean)
        res_zero = eval_accuracy_with_intervention(model, dataset, iv_zero)
        head_profiles.append(
            {
                "head": h,
                "exact_rule_slot_attn": round(float(lookup_sum[h] / max(step_events, 1)), 4),
                "mode_token_attn": round(float(mode_sum[h] / max(step_events, 1)), 4),
                "state_self_attn": round(float(self_sum[h] / max(step_events, 1)), 4),
                "attn_entropy": round(float(entropy_sum[h] / max(step_events, 1)), 4),
                "mean_ablate_acc": res_mean["accuracy"],
                "mean_ablate_acc_drop": round(clean["accuracy"] - res_mean["accuracy"], 4),
                "mean_ablate_margin_drop": round(clean["logit_margin"] - res_mean["logit_margin"], 4),
                "zero_ablate_acc": res_zero["accuracy"],
            }
        )

    # Exhaustive 2^H head subset evaluation (keep `subset`, mean-ablate the rest)
    all_heads = set(range(n_heads))
    subset_results: list[dict[str, Any]] = []
    for r in range(n_heads + 1):
        for keep_tuple in itertools.combinations(range(n_heads), r):
            ablate_set = all_heads - set(keep_tuple)
            iv = (
                CircuitIntervention(ablate_heads=ablate_set, head_fill=baselines["head_mean"])
                if ablate_set
                else None
            )
            res = eval_accuracy_with_intervention(model, dataset, iv)
            subset_results.append(
                {
                    "kept_heads": list(keep_tuple),
                    "num_kept": r,
                    "accuracy": res["accuracy"],
                    "logit_margin": res["logit_margin"],
                }
            )

    # Identify minimal head subset achieving >= 95% accuracy (or highest accuracy for smallest size)
    passing = [s for s in subset_results if s["accuracy"] >= 0.95]
    if passing:
        minimal_subset = min(passing, key=lambda s: (s["num_kept"], -s["accuracy"], -s["logit_margin"]))
    else:
        minimal_subset = max(subset_results, key=lambda s: (s["accuracy"], -s["num_kept"]))

    ranked_heads = [
        p["head"]
        for p in sorted(
            head_profiles,
            key=lambda p: (p["mean_ablate_acc_drop"], p["mean_ablate_margin_drop"], p["exact_rule_slot_attn"]),
            reverse=True,
        )
    ]

    return {
        "clean": clean,
        "head_profiles": head_profiles,
        "ranked_heads": ranked_heads,
        "minimal_head_circuit": minimal_subset,
        "all_head_subsets": subset_results,
    }


def analyze_mlp_neurons(
    model: TinyLoopedThinker,
    dataset: PointerChasingDataset,
    baselines: dict[str, torch.Tensor],
    k_grid: tuple[int, ...] = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128),
    random_trials: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute activation*gradient attribution, single-neuron ablation, and Top-K circuit curves."""
    model.eval()
    d_ff = model.d_ff
    loader = DataLoader(dataset, batch_size=128, shuffle=False)

    # 1. Gradient * Activation attribution at [STATE] position across all thinking steps
    abs_attr = torch.zeros(d_ff, dtype=torch.float64)
    signed_attr = torch.zeros(d_ff, dtype=torch.float64)
    total_samples = 0

    for batch in loader:
        model.zero_grad(set_to_none=True)
        out = model(
            batch["table"],
            batch["start"],
            num_steps=batch["hops"],
            mode=batch["mode"],
            record_trace=True,
            retain_grad_traces=True,
        )
        logits = out.final_logits
        target = batch["target"]
        bsz = int(target.numel())

        # Objective: correct-class logit margin (higher = better correct output)
        true_logits = logits[torch.arange(bsz), target]
        margin = (true_logits - logits.mean(dim=-1)).sum()
        margin.backward()

        for tr in out.traces:
            act = tr.mlp_hidden[:, -1, :].detach()          # [B, d_ff]
            grad = tr.mlp_hidden.grad[:, -1, :].detach()    # [B, d_ff]
            prod = act * grad
            abs_attr += prod.abs().sum(dim=0).double()
            signed_attr += prod.sum(dim=0).double()
        total_samples += bsz

    model.zero_grad(set_to_none=True)
    abs_attr = abs_attr / max(total_samples, 1)
    signed_attr = signed_attr / max(total_samples, 1)

    # 2. Single-neuron mean-ablation scan across all d_ff neurons
    clean = eval_accuracy_with_intervention(model, dataset, intervention=None)
    single_ablate_margin_drop = np.zeros(d_ff, dtype=np.float64)
    single_ablate_acc_drop = np.zeros(d_ff, dtype=np.float64)

    for j in range(d_ff):
        iv = CircuitIntervention(ablate_neurons={j}, neuron_fill=baselines["neuron_mean"])
        res = eval_accuracy_with_intervention(model, dataset, iv)
        single_ablate_margin_drop[j] = clean["logit_margin"] - res["logit_margin"]
        single_ablate_acc_drop[j] = clean["accuracy"] - res["accuracy"]

    # Combined causal importance rank (normalized grad*act + positive single-neuron ablation drop)
    attr_norm = abs_attr.numpy() / (abs_attr.numpy().max() + 1e-9)
    abl_pos = np.maximum(single_ablate_margin_drop, 0.0)
    abl_norm = abl_pos / (abl_pos.max() + 1e-9)
    combined_score = 0.5 * attr_norm + 0.5 * abl_norm
    ranked_neurons = np.argsort(-combined_score).tolist()

    # 3. Minimal circuit sufficiency (keep top-k) & necessity (ablate top-k) vs random-k control
    rng = np.random.default_rng(seed)
    all_neurons = set(range(d_ff))
    curves: list[dict[str, Any]] = []

    for k in k_grid:
        k_clamped = min(k, d_ff)
        top_k = set(ranked_neurons[:k_clamped])

        # Sufficiency: keep ONLY top-k (mean-ablate the remaining d_ff - k)
        ablate_non_top = all_neurons - top_k
        iv_keep_top = (
            CircuitIntervention(ablate_neurons=ablate_non_top, neuron_fill=baselines["neuron_mean"])
            if ablate_non_top
            else None
        )
        res_keep_top = eval_accuracy_with_intervention(model, dataset, iv_keep_top)

        # Necessity: ablate ONLY top-k (keep the rest)
        iv_drop_top = CircuitIntervention(ablate_neurons=top_k, neuron_fill=baselines["neuron_mean"])
        res_drop_top = eval_accuracy_with_intervention(model, dataset, iv_drop_top)

        # Random control: keep k random neurons (averaged over random_trials)
        rand_keep_accs: list[float] = []
        rand_drop_accs: list[float] = []
        for _ in range(random_trials):
            rand_k = set(rng.choice(d_ff, size=k_clamped, replace=False).tolist())
            iv_rk = (
                CircuitIntervention(
                    ablate_neurons=all_neurons - rand_k, neuron_fill=baselines["neuron_mean"]
                )
                if len(rand_k) < d_ff
                else None
            )
            rand_keep_accs.append(eval_accuracy_with_intervention(model, dataset, iv_rk)["accuracy"])
            iv_rd = CircuitIntervention(ablate_neurons=rand_k, neuron_fill=baselines["neuron_mean"])
            rand_drop_accs.append(eval_accuracy_with_intervention(model, dataset, iv_rd)["accuracy"])

        curves.append(
            {
                "k": k_clamped,
                "keep_top_k_acc": res_keep_top["accuracy"],
                "keep_top_k_margin": res_keep_top["logit_margin"],
                "keep_random_k_acc_mean": round(float(np.mean(rand_keep_accs)), 4),
                "ablate_top_k_acc": res_drop_top["accuracy"],
                "ablate_random_k_acc_mean": round(float(np.mean(rand_drop_accs)), 4),
            }
        )

    top_neuron_details = [
        {
            "neuron": int(idx),
            "combined_score": round(float(combined_score[idx]), 4),
            "abs_grad_act_attr": round(float(abs_attr[idx].item()), 4),
            "signed_grad_act_attr": round(float(signed_attr[idx].item()), 4),
            "single_ablate_margin_drop": round(float(single_ablate_margin_drop[idx]), 4),
            "single_ablate_acc_drop": round(float(single_ablate_acc_drop[idx]), 4),
        }
        for idx in ranked_neurons[:20]
    ]

    return {
        "clean": clean,
        "d_ff": d_ff,
        "ranked_neurons": ranked_neurons,
        "combined_scores": [round(float(x), 5) for x in combined_score.tolist()],
        "top_20_neurons": top_neuron_details,
        "circuit_curves": curves,
    }


@torch.no_grad()
def run_thought_transplant(
    model: TinyLoopedThinker,
    core_heads: list[int],
    num_pairs: int = 200,
    total_hops: int = 6,
    patch_step: int = 2,
    seed: int = 777,
) -> dict[str, Any]:
    """Counterfactual Activation Patching ("Thought Transplant") experiment.

    For pairs (A, B) of unseen `total_hops`-step problems where s_A(patch_step) != s_B(patch_step):
    We run Problem B, but at step `patch_step` ONLY, we transplant:
      (1) State transplant: `state_after[patch_step]` from A into B.
      (2) Surgical core-head transplant: ONLY the `core_heads` attention output at step `patch_step`
          from A into B (leaving B's rule table, non-core heads, and all other steps untouched!).

    Expected counterfactual target:
      Starting from A's state at `patch_step`, apply Problem B's rule table for the remaining
      `total_hops - patch_step` steps!
    """
    model.eval()
    v = model.num_nodes
    ds_a = PointerChasingDataset(
        num_samples=num_pairs * 2,
        num_nodes=v,
        hop_choices=(total_hops,),
        mode=RULE_MODE_STANDARD,
        seed=seed,
        prefer_permutations=True,
    )
    ds_b = PointerChasingDataset(
        num_samples=num_pairs * 2,
        num_nodes=v,
        hop_choices=(total_hops,),
        mode=RULE_MODE_STANDARD,
        seed=seed + 500,
        exclude_tables=ds_a.table_signatures,
        prefer_permutations=True,
    )

    # Filter pairs where state at `patch_step` genuinely differs between A and B
    tables_a, starts_a = [], []
    tables_b, starts_b = [], []
    cf_trajs = []
    orig_b_targets = []
    a_state_at_patch = []

    for i in range(len(ds_a)):
        item_a = ds_a[i]
        item_b = ds_b[i]
        s_a_p = int(item_a["trajectory"][patch_step].item())
        s_b_p = int(item_b["trajectory"][patch_step].item())
        if s_a_p == s_b_p:
            continue

        # Compute exact counterfactual trajectory: B's steps 0..patch_step-1, then A's state at patch_step,
        # then follow B's rule table from s_a_p for remaining hops!
        table_b_np = item_b["table"].numpy()
        cf_suffix = [s_a_p]
        cur = s_a_p
        for _ in range(total_hops - patch_step):
            cur = apply_rule_step(table_b_np, cur, RULE_MODE_STANDARD, v)
            cf_suffix.append(cur)

        # Avoid degenerate cases where counterfactual final answer accidentally equals original B answer
        if cf_suffix[-1] == int(item_b["target"].item()):
            continue

        tables_a.append(item_a["table"])
        starts_a.append(item_a["start"])
        tables_b.append(item_b["table"])
        starts_b.append(item_b["start"])
        cf_trajs.append(cf_suffix)
        orig_b_targets.append(int(item_b["target"].item()))
        a_state_at_patch.append(s_a_p)

        if len(tables_a) >= num_pairs:
            break

    tab_a = torch.stack(tables_a)
    st_a = torch.stack(starts_a)
    tab_b = torch.stack(tables_b)
    st_b = torch.stack(starts_b)
    cf_final = torch.tensor([t[-1] for t in cf_trajs], dtype=torch.long)
    cf_at_patch = torch.tensor(a_state_at_patch, dtype=torch.long)
    orig_b_final = torch.tensor(orig_b_targets, dtype=torch.long)

    out_a = model(tab_a, st_a, num_steps=total_hops, record_trace=True)
    out_b = model(tab_b, st_b, num_steps=total_hops, record_trace=True)

    # Experiment 1: Latent working-state transplant at `patch_step`
    iv_state = CircuitIntervention(
        patch_state_after={patch_step: out_a.traces[patch_step - 1].state_after}
    )
    out_b_state_patched = model(tab_b, st_b, num_steps=total_hops, intervention=iv_state)
    preds_state = out_b_state_patched.step_logits.argmax(dim=-1)  # [N, total_hops]

    # Experiment 2: Surgical core-head output transplant at `patch_step` ONLY
    head_patch_map = {
        h: out_a.traces[patch_step - 1].head_outputs[:, h, :, :]
        for h in core_heads
    }
    iv_heads = CircuitIntervention(patch_head_outputs={patch_step: head_patch_map})
    out_b_head_patched = model(tab_b, st_b, num_steps=total_hops, intervention=iv_heads)
    preds_heads = out_b_head_patched.step_logits.argmax(dim=-1)

    # Control: Transplant NON-core heads at `patch_step`
    non_core_heads = [h for h in range(model.n_heads) if h not in core_heads]
    control_hijack_rate = 0.0
    if non_core_heads:
        ctrl_map = {
            h: out_a.traces[patch_step - 1].head_outputs[:, h, :, :]
            for h in non_core_heads
        }
        iv_ctrl = CircuitIntervention(patch_head_outputs={patch_step: ctrl_map})
        out_b_ctrl = model(tab_b, st_b, num_steps=total_hops, intervention=iv_ctrl)
        preds_ctrl = out_b_ctrl.step_logits.argmax(dim=-1)
        control_hijack_rate = float((preds_ctrl[:, -1] == cf_final).float().mean().item())

    # Concrete qualitative example for inspection
    ex_idx = 0
    ex = {
        "problem_b_table": tab_b[ex_idx].tolist(),
        "problem_b_start": int(st_b[ex_idx].item()),
        "original_b_steps": out_b.step_logits[ex_idx].argmax(dim=-1).tolist(),
        "transplanted_state_from_a_at_step": int(a_state_at_patch[ex_idx]),
        "expected_counterfactual_suffix_from_step": cf_trajs[ex_idx],
        "actual_head_patched_steps": preds_heads[ex_idx].tolist(),
        "actual_state_patched_steps": preds_state[ex_idx].tolist(),
    }

    return {
        "num_pairs": len(tables_a),
        "total_hops": total_hops,
        "patch_step": patch_step,
        "core_heads_patched": core_heads,
        "non_core_heads_control": non_core_heads,
        "clean_b_accuracy": round(float((out_b.final_logits.argmax(-1) == orig_b_final).float().mean().item()), 4),
        "state_transplant_step_hijack_rate": round(
            float((preds_state[:, patch_step - 1] == cf_at_patch).float().mean().item()), 4
        ),
        "state_transplant_final_counterfactual_rate": round(
            float((preds_state[:, -1] == cf_final).float().mean().item()), 4
        ),
        "core_head_transplant_step_hijack_rate": round(
            float((preds_heads[:, patch_step - 1] == cf_at_patch).float().mean().item()), 4
        ),
        "core_head_transplant_final_counterfactual_rate": round(
            float((preds_heads[:, -1] == cf_final).float().mean().item()), 4
        ),
        "non_core_head_control_counterfactual_rate": round(control_hijack_rate, 4),
        "qualitative_example": ex,
    }


def run_stage3_analysis(
    checkpoint_path: str | Path = "checkpoints/stage2_looped_thinker.pt",
    output_path: str | Path = "experiments/stage3_circuit_map.json",
    eval_samples: int = 400,
    seed: int = 303,
) -> dict[str, Any]:
    """Run full Stage 3 white-box circuit anatomy and persist the surgical circuit map."""
    ckpt = torch.load(checkpoint_path, weights_only=False)
    model = TinyLoopedThinker(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Use unseen 4-hop + 8-hop permutation graphs (hard, zero fixed-point shortcuts!)
    eval_ds = PointerChasingDataset(
        num_samples=eval_samples,
        num_nodes=model.num_nodes,
        hop_choices=(4, 6, 8),
        mode=RULE_MODE_STANDARD,
        seed=seed,
        prefer_permutations=True,
    )

    print("=== Stage 3: White-Box Circuit Discovery ===", flush=True)
    baselines = collect_mean_baselines(model, eval_ds)

    head_report = analyze_attention_heads(model, eval_ds, baselines)
    core_heads = head_report["minimal_head_circuit"]["kept_heads"]
    print(
        f"[Attention Heads] Minimal circuit (acc={head_report['minimal_head_circuit']['accuracy']:.3f}): "
        f"heads={core_heads}",
        flush=True,
    )
    for hp in head_report["head_profiles"]:
        print(
            f"  Head {hp['head']}: rule_slot_attn={hp['exact_rule_slot_attn']:.3f} | "
            f"mode_attn={hp['mode_token_attn']:.3f} | self_attn={hp['state_self_attn']:.3f} | "
            f"mean_ablate_acc={hp['mean_ablate_acc']:.3f} (drop={hp['mean_ablate_acc_drop']:+.3f})",
            flush=True,
        )

    mlp_report = analyze_mlp_neurons(model, eval_ds, baselines, seed=seed)
    print("\n[MLP 128 Neurons] Circuit Sufficiency (Keep Top-K vs Keep Random-K) & Necessity (Ablate Top-K):", flush=True)
    for row in mlp_report["circuit_curves"]:
        print(
            f"  K={row['k']:3d}/128 | Keep Top-K={row['keep_top_k_acc']:.3f} "
            f"(vs Random-K={row['keep_random_k_acc_mean']:.3f}) | "
            f"Ablate Top-K={row['ablate_top_k_acc']:.3f} "
            f"(vs Ablate Random-K={row['ablate_random_k_acc_mean']:.3f})",
            flush=True,
        )

    transplant_heads = core_heads if core_heads else [head_report["ranked_heads"][0]]
    transplant_report = run_thought_transplant(
        model, core_heads=transplant_heads, num_pairs=200, total_hops=6, patch_step=2, seed=seed + 10
    )
    print("\n[Causal Thought Transplant (6-hop, patched at step 2 ONLY)]:", flush=True)
    print(
        f"  Core heads {transplant_heads} transplant -> step2 hijack={transplant_report['core_head_transplant_step_hijack_rate']:.3f}, "
        f"final step-6 counterfactual match={transplant_report['core_head_transplant_final_counterfactual_rate']:.3f}",
        flush=True,
    )
    print(
        f"  Non-core heads {transplant_report['non_core_heads_control']} control -> "
        f"final step-6 counterfactual match={transplant_report['non_core_head_control_counterfactual_rate']:.3f}",
        flush=True,
    )
    print(
        f"  Latent state transplant -> final step-6 counterfactual match="
        f"{transplant_report['state_transplant_final_counterfactual_rate']:.3f}",
        flush=True,
    )

    report = {
        "checkpoint": str(checkpoint_path),
        "eval_samples": eval_samples,
        "attention_heads": head_report,
        "mlp_neurons": mlp_report,
        "thought_transplant": transplant_report,
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Stage 3 circuit map to {out_file}", flush=True)
    return report


if __name__ == "__main__":
    run_stage3_analysis()
