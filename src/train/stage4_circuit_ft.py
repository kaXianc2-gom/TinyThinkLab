"""Stage 4: Circuit-Guided Fine-Tuning vs Full FT & Random-Mask Control.

Uses the surgical circuit map discovered in Stage 3:
  - Core lookup heads (e.g. [0, 2, 3]): locked via exact per-head gradient masks
    on w_q, w_k, w_v (rows) and w_o (columns), preserving the 97.6%-accurate rule addressing.
  - Redundant backup head (e.g. Head 1): unlocked to repurpose as a [MODE] / condition reader.
  - Idle 128-neuron MLP (ln2, fc1, fc2) + mode_embed: unlocked to learn the new nonlinear rule.

Compares 4 strategies under identical few-shot budgets, optimizer, and seeds:
  1. full_ft             : all 35,208 parameters trainable
  2. random_mask_ft      : exact same trainable param count as circuit_surgical, randomly chosen
  3. circuit_mlp_only    : freeze all attention/embeddings/readout; unlock only MLP + mode_embed
  4. circuit_surgical    : lock Stage-3 core lookup heads + embeddings/readout;
                           unlock ONLY Stage-3 spare capacity (backup head + idle MLP + mode_embed)
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from src.interp.circuit_analyzer import (
    analyze_attention_heads,
    collect_mean_baselines,
    eval_accuracy_with_intervention,
)
from src.models.whitebox_thinker import CircuitIntervention, TinyLoopedThinker
from src.tasks.pointer_chasing import (
    RULE_MODE_PARITY,
    RULE_MODE_SHIFTED,
    RULE_MODE_STANDARD,
    PointerChasingDataset,
)
from src.train.stage2_train import evaluate_model, set_global_seed


def build_gradient_masks(
    model: TinyLoopedThinker,
    strategy: str,
    core_heads: list[int],
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], int]:
    """Build exact binary float masks {param_name: tensor} controlling which weights update.

    Returns (masks_dict, num_trainable_scalar_params).
    """
    n_heads = model.n_heads
    d_head = model.d_model // n_heads
    backup_heads = [h for h in range(n_heads) if h not in core_heads]

    masks: dict[str, torch.Tensor] = {}

    if strategy == "full_ft":
        for name, p in model.named_parameters():
            masks[name] = torch.ones_like(p)

    elif strategy == "circuit_mlp_only":
        unlocked_prefixes = ("mode_embed.", "think_block.ln2.", "think_block.mlp.")
        for name, p in model.named_parameters():
            if name.startswith(unlocked_prefixes):
                masks[name] = torch.ones_like(p)
            else:
                masks[name] = torch.zeros_like(p)

    elif strategy == "circuit_surgical":
        unlocked_prefixes = ("mode_embed.", "think_block.ln2.", "think_block.mlp.")
        for name, p in model.named_parameters():
            if name.startswith(unlocked_prefixes):
                masks[name] = torch.ones_like(p)
            elif name in (
                "think_block.attn.w_q.weight",
                "think_block.attn.w_k.weight",
                "think_block.attn.w_v.weight",
            ):
                m = torch.zeros_like(p)
                for h in backup_heads:
                    m[h * d_head : (h + 1) * d_head, :] = 1.0
                masks[name] = m
            elif name == "think_block.attn.w_o.weight":
                m = torch.zeros_like(p)
                for h in backup_heads:
                    m[:, h * d_head : (h + 1) * d_head] = 1.0
                masks[name] = m
            else:
                masks[name] = torch.zeros_like(p)

    elif strategy == "random_mask_ft":
        # Match exact scalar trainable parameter budget of `circuit_surgical`
        _, target_budget = build_gradient_masks(
            model, strategy="circuit_surgical", core_heads=core_heads, seed=seed
        )
        total_params = sum(p.numel() for p in model.parameters())
        rng = np.random.default_rng(seed + 1337)
        flat_mask = np.zeros(total_params, dtype=np.float32)
        chosen = rng.choice(total_params, size=target_budget, replace=False)
        flat_mask[chosen] = 1.0

        offset = 0
        for name, p in model.named_parameters():
            n = p.numel()
            masks[name] = torch.from_numpy(flat_mask[offset : offset + n]).view_as(p).to(p.device)
            offset += n
    else:
        raise ValueError(f"Unknown fine-tuning strategy: {strategy}")

    trainable_count = int(sum(int(m.sum().item()) for m in masks.values()))
    return masks, trainable_count


def finetune_with_masks(
    base_model: TinyLoopedThinker,
    train_dataset: torch.utils.data.Dataset,
    masks: dict[str, torch.Tensor],
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> TinyLoopedThinker:
    """Fine-tune a fresh copy of `base_model` applying exact parameter/head gradient masks."""
    set_global_seed(seed)
    model = copy.deepcopy(base_model)

    # Save exact frozen snapshot so AdamW weight decay CANNOT drift masked-out parameters!
    frozen_snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    for _epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            out = model(
                batch["table"],
                batch["start"],
                num_steps=batch["hops"],
                mode=batch["mode"],
            )
            loss = F.cross_entropy(out.final_logits, batch["target"])
            optimizer.zero_grad()
            loss.backward()

            # Apply exact gradient masks before clipping & optimizer step
            for name, p in model.named_parameters():
                if p.grad is not None:
                    p.grad.mul_(masks[name])

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Strictly restore masked-out weights so decoupled weight_decay causes ZERO drift
            with torch.no_grad():
                for name, p in model.named_parameters():
                    m = masks[name]
                    if not bool(torch.all(m == 1.0)):
                        p.copy_(p * m + frozen_snapshot[name] * (1.0 - m))

        scheduler.step()

    model.eval()
    return model


def run_benchmark_scenario(
    base_model: TinyLoopedThinker,
    core_heads: list[int],
    scenario_name: str,
    new_mode: int,
    n_new_train: int,
    n_old_replay: int,
    epochs: int = 50,
    lr: float = 3e-3,
    seeds: tuple[int, ...] = (42, 43, 44),
    eval_size: int = 400,
) -> tuple[dict[str, Any], dict[str, TinyLoopedThinker]]:
    """Run 4 strategies across multiple seeds on a few-shot fine-tuning scenario."""
    strategies = ("full_ft", "random_mask_ft", "circuit_mlp_only", "circuit_surgical")
    v = base_model.num_nodes

    # Fixed, strictly disjoint evaluation sets (ID 1-4 hops & OOD 5-10 hops for both new & old rules)
    new_val_ds = PointerChasingDataset(
        num_samples=eval_size, num_nodes=v, hop_choices=(1, 2, 3, 4),
        mode=new_mode, seed=5000 + new_mode * 100, prefer_permutations=True,
    )
    used_eval = set(new_val_ds.table_signatures)
    new_ood_ds = PointerChasingDataset(
        num_samples=eval_size, num_nodes=v, hop_choices=(5, 6, 7, 8, 9, 10),
        mode=new_mode, seed=5100 + new_mode * 100, exclude_tables=used_eval, prefer_permutations=True,
    )
    used_eval |= new_ood_ds.table_signatures

    old_ood_ds = PointerChasingDataset(
        num_samples=eval_size, num_nodes=v, hop_choices=(5, 6, 7, 8, 9, 10),
        mode=RULE_MODE_STANDARD, seed=5200 + new_mode * 100, exclude_tables=used_eval, prefer_permutations=True,
    )
    used_eval |= old_ood_ds.table_signatures

    print(
        f"\n=== Scenario {scenario_name} (new_mode={new_mode}, n_new={n_new_train}, "
        f"n_old_replay={n_old_replay}, seeds={seeds}) ===",
        flush=True,
    )

    strategy_runs: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    last_models: dict[str, TinyLoopedThinker] = {}

    for seed in seeds:
        new_train_ds = PointerChasingDataset(
            num_samples=n_new_train, num_nodes=v, hop_choices=(1, 2, 3, 4),
            mode=new_mode, seed=seed * 17 + new_mode, exclude_tables=used_eval,
        )
        if n_old_replay > 0:
            old_replay_ds = PointerChasingDataset(
                num_samples=n_old_replay, num_nodes=v, hop_choices=(1, 2, 3, 4),
                mode=RULE_MODE_STANDARD, seed=seed * 31 + 7, exclude_tables=used_eval,
            )
            train_ds: torch.utils.data.Dataset = ConcatDataset([new_train_ds, old_replay_ds])
        else:
            train_ds = new_train_ds

        for strat in strategies:
            masks, trainable_params = build_gradient_masks(
                base_model, strategy=strat, core_heads=core_heads, seed=seed
            )
            t0 = time.perf_counter()
            ft_model = finetune_with_masks(
                base_model, train_ds, masks=masks, epochs=epochs, batch_size=32, lr=lr, seed=seed
            )
            dt = round(time.perf_counter() - t0, 2)

            res_new_val = evaluate_model(ft_model, new_val_ds, is_looped=True)
            res_new_ood = evaluate_model(ft_model, new_ood_ds, is_looped=True)
            res_old_ood = evaluate_model(ft_model, old_ood_ds, is_looped=True)

            strategy_runs[strat].append(
                {
                    "seed": seed,
                    "trainable_params": trainable_params,
                    "seconds": dt,
                    "new_val_acc": res_new_val["accuracy"],
                    "new_ood_acc": res_new_ood["accuracy"],
                    "new_ood_inter_thought": res_new_ood.get("intermediate_thought_accuracy", 0.0),
                    "old_ood_acc": res_old_ood["accuracy"],
                }
            )
            if seed == seeds[0]:
                last_models[strat] = ft_model

    summary: dict[str, Any] = {}
    for strat in strategies:
        runs = strategy_runs[strat]
        def _mean_std(key: str) -> dict[str, float]:
            vals = [r[key] for r in runs]
            return {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }

        summary[strat] = {
            "trainable_params": runs[0]["trainable_params"],
            "new_val_acc": _mean_std("new_val_acc"),
            "new_ood_acc": _mean_std("new_ood_acc"),
            "new_ood_inter_thought": _mean_std("new_ood_inter_thought"),
            "old_ood_acc": _mean_std("old_ood_acc"),
            "runs": runs,
        }
        print(
            f"  [{strat:18s}] params={runs[0]['trainable_params']:5d} | "
            f"New Val(1-4h)={summary[strat]['new_val_acc']['mean']:.3f}±{summary[strat]['new_val_acc']['std']:.3f} | "
            f"New OOD(5-10h)={summary[strat]['new_ood_acc']['mean']:.3f}±{summary[strat]['new_ood_acc']['std']:.3f} | "
            f"Old OOD Retention={summary[strat]['old_ood_acc']['mean']:.3f}±{summary[strat]['old_ood_acc']['std']:.3f}",
            flush=True,
        )

    return {
        "scenario": scenario_name,
        "new_mode": new_mode,
        "n_new_train": n_new_train,
        "n_old_replay": n_old_replay,
        "epochs": epochs,
        "seeds": list(seeds),
        "strategies": summary,
    }, last_models


@torch.no_grad()
def run_post_surgery_anatomy(
    ft_model: TinyLoopedThinker,
    new_mode: int,
    seed: int = 888,
) -> dict[str, Any]:
    """Re-dissect the fine-tuned surgical model to verify MLP wakeup & backup head repurposing!"""
    v = ft_model.num_nodes
    old_ds = PointerChasingDataset(
        num_samples=300, num_nodes=v, hop_choices=(4, 6, 8),
        mode=RULE_MODE_STANDARD, seed=seed, prefer_permutations=True,
    )
    new_ds = PointerChasingDataset(
        num_samples=300, num_nodes=v, hop_choices=(4, 6, 8),
        mode=new_mode, seed=seed + 100, prefer_permutations=True,
    )

    old_base = collect_mean_baselines(ft_model, old_ds)
    new_base = collect_mean_baselines(ft_model, new_ds)

    old_heads = analyze_attention_heads(ft_model, old_ds, old_base)
    new_heads = analyze_attention_heads(ft_model, new_ds, new_base)

    all_mlp = set(range(ft_model.d_ff))
    old_clean = eval_accuracy_with_intervention(ft_model, old_ds, None)
    old_no_mlp = eval_accuracy_with_intervention(
        ft_model, old_ds, CircuitIntervention(ablate_neurons=all_mlp, neuron_fill=old_base["neuron_mean"])
    )
    new_clean = eval_accuracy_with_intervention(ft_model, new_ds, None)
    new_no_mlp = eval_accuracy_with_intervention(
        ft_model, new_ds, CircuitIntervention(ablate_neurons=all_mlp, neuron_fill=new_base["neuron_mean"])
    )

    print("\n=== Experiment 4C: Post-Surgery White-Box Re-Anatomy (Modularity Check) ===", flush=True)
    print(
        f"  OLD rule (mode=0): clean_acc={old_clean['accuracy']:.3f} -> "
        f"ALL-128-MLP-ablated_acc={old_no_mlp['accuracy']:.3f} "
        f"(drop={old_clean['accuracy'] - old_no_mlp['accuracy']:+.3f})",
        flush=True,
    )
    print(
        f"  NEW rule (mode={new_mode}): clean_acc={new_clean['accuracy']:.3f} -> "
        f"ALL-128-MLP-ablated_acc={new_no_mlp['accuracy']:.3f} "
        f"(drop={new_clean['accuracy'] - new_no_mlp['accuracy']:+.3f})",
        flush=True,
    )
    print("  Head attention profile on NEW rule (watch Backup Head 1!):", flush=True)
    for hp in new_heads["head_profiles"]:
        print(
            f"    Head {hp['head']}: rule_slot_attn={hp['exact_rule_slot_attn']:.3f} | "
            f"mode_attn={hp['mode_token_attn']:.3f} | self_attn={hp['state_self_attn']:.3f} | "
            f"mean_ablate_acc={hp['mean_ablate_acc']:.3f}",
            flush=True,
        )

    return {
        "new_mode": new_mode,
        "old_rule_mlp_ablation": {
            "clean": old_clean,
            "all_mlp_ablated": old_no_mlp,
            "acc_drop": round(old_clean["accuracy"] - old_no_mlp["accuracy"], 4),
        },
        "new_rule_mlp_ablation": {
            "clean": new_clean,
            "all_mlp_ablated": new_no_mlp,
            "acc_drop": round(new_clean["accuracy"] - new_no_mlp["accuracy"], 4),
        },
        "old_rule_head_profiles": old_heads["head_profiles"],
        "new_rule_head_profiles": new_heads["head_profiles"],
    }


def run_stage4_experiments(
    checkpoint_path: str | Path = "checkpoints/stage2_looped_thinker.pt",
    circuit_map_path: str | Path = "experiments/stage3_circuit_map.json",
    output_path: str | Path = "experiments/stage4_circuit_ft_results.json",
    save_surgical_ckpt: str | Path = "checkpoints/stage4_surgical_parity.pt",
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Run full Stage 4 benchmark suite (4A, 4B, 4C) and save report + best surgical model."""
    ckpt = torch.load(checkpoint_path, weights_only=False)
    base_model = TinyLoopedThinker(**ckpt["model_kwargs"])
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()

    circuit_map = json.loads(Path(circuit_map_path).read_text(encoding="utf-8"))
    core_heads = list(circuit_map["attention_heads"]["minimal_head_circuit"]["kept_heads"])
    print(f"Loaded Stage 3 Circuit Map: core_heads={core_heads}, backup_heads={[h for h in range(base_model.n_heads) if h not in core_heads]}", flush=True)

    # 4A: Ultra-few-shot pure new rule adaptation (SHIFTED: f(s)+1 mod 8, only 160 examples!)
    res_4a, _ = run_benchmark_scenario(
        base_model=base_model,
        core_heads=core_heads,
        scenario_name="4A_FewShot_Shifted_160",
        new_mode=RULE_MODE_SHIFTED,
        n_new_train=160,
        n_old_replay=0,
        epochs=60,
        lr=3e-3,
        seeds=seeds,
    )

    # 4B: Continual Multi-Rule Conditional Logic (PARITY: even->f(s), odd->(f(s)+1)%8)
    res_4b, models_4b = run_benchmark_scenario(
        base_model=base_model,
        core_heads=core_heads,
        scenario_name="4B_Continual_Parity_300new_150old",
        new_mode=RULE_MODE_PARITY,
        n_new_train=300,
        n_old_replay=150,
        epochs=60,
        lr=3e-3,
        seeds=seeds,
    )

    # Save the seed-0 surgical parity model for inspection & Stage 5 report
    surgical_model = models_4b["circuit_surgical"]
    Path(save_surgical_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": surgical_model.state_dict(),
            "model_kwargs": ckpt["model_kwargs"],
            "core_heads_locked": core_heads,
        },
        save_surgical_ckpt,
    )

    # 4C: Post-surgery white-box re-anatomy on the surgical parity model
    res_4c = run_post_surgery_anatomy(surgical_model, new_mode=RULE_MODE_PARITY)

    report = {
        "core_heads_from_stage3": core_heads,
        "experiment_4a": res_4a,
        "experiment_4b": res_4b,
        "experiment_4c_post_surgery_anatomy": res_4c,
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Stage 4 report to {out_file}", flush=True)
    return report


if __name__ == "__main__":
    run_stage4_experiments()
