"""Stage 2 training & evaluation pipeline for TinyLoopedThinker vs non-looped baselines.

Key scientific properties:
- Final-answer-only supervision: during training on hops 1..4, the loss ONLY sees s_n,
  never the intermediate states s_1..s_{n-1}.
- Disjoint graphs across train, val (1..4 hops), and OOD (5..10 hops).
- Measures both per-hop final accuracy and emergent intermediate latent-thought accuracy
  (how well the model's unguided internal step predictions match true trajectories).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.whitebox_thinker import TinyLoopedThinker, TinySinglePassBaseline
from src.tasks.pointer_chasing import (
    RULE_MODE_STANDARD,
    PointerChasingDataset,
    build_disjoint_splits,
)


def set_global_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


@dataclass
class TrainConfig:
    num_nodes: int = 8
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    train_size: int = 8000
    val_size: int = 1000
    ood_size: int = 1800
    train_hops: tuple[int, ...] = (1, 2, 3, 4)
    ood_hops: tuple[int, ...] = (5, 6, 7, 8, 9, 10)
    batch_size: int = 128
    epochs: int = 30
    lr: float = 3e-3
    weight_decay: float = 1e-2
    seed: int = 42


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataset: PointerChasingDataset,
    batch_size: int = 256,
    is_looped: bool = True,
) -> dict[str, Any]:
    """Evaluate overall accuracy, per-hop accuracy, loss, and latent thought fidelity."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total_correct = 0
    total_count = 0
    total_loss = 0.0

    per_hop_correct: dict[int, int] = {}
    per_hop_total: dict[int, int] = {}

    # For looped thinker: check how closely unguided step predictions match true intermediate states
    inter_correct = 0
    inter_total = 0

    for batch in loader:
        table = batch["table"]
        start = batch["start"]
        hops = batch["hops"]
        mode = batch["mode"]
        target = batch["target"]
        traj = batch["trajectory"]  # [B, max_hops + 1], col 0 is s_0, col t is s_t

        if is_looped:
            out = model(table, start, num_steps=hops, mode=mode)
            logits = out.final_logits
            step_preds = out.step_logits.argmax(dim=-1)  # [B, K_batch]
            bsz = table.shape[0]
            for i in range(bsz):
                h_i = int(hops[i].item())
                # Intermediate steps 1 .. h_i - 1 (exclude final supervised step h_i)
                for step_idx in range(1, h_i):
                    true_s = int(traj[i, step_idx].item())
                    if true_s >= 0:
                        inter_total += 1
                        if int(step_preds[i, step_idx - 1].item()) == true_s:
                            inter_correct += 1
        else:
            logits = model(table, start, hops=hops, mode=mode)

        loss = F.cross_entropy(logits, target, reduction="sum")
        preds = logits.argmax(dim=-1)
        correct_mask = preds == target

        total_loss += float(loss.item())
        total_correct += int(correct_mask.sum().item())
        total_count += int(target.numel())

        for h_val, ok in zip(hops.tolist(), correct_mask.tolist()):
            per_hop_total[h_val] = per_hop_total.get(h_val, 0) + 1
            per_hop_correct[h_val] = per_hop_correct.get(h_val, 0) + int(ok)

    per_hop_acc = {
        str(h): round(per_hop_correct[h] / per_hop_total[h], 4)
        for h in sorted(per_hop_total)
    }
    res: dict[str, Any] = {
        "accuracy": round(total_correct / max(total_count, 1), 4),
        "loss": round(total_loss / max(total_count, 1), 4),
        "per_hop_accuracy": per_hop_acc,
    }
    if is_looped and inter_total > 0:
        res["intermediate_thought_accuracy"] = round(inter_correct / inter_total, 4)
    return res


def train_single_model(
    model: nn.Module,
    train_ds: PointerChasingDataset,
    val_ds: PointerChasingDataset,
    ood_ds: PointerChasingDataset,
    cfg: TrainConfig,
    is_looped: bool = True,
    label: str = "model",
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a model with final-answer-only cross-entropy and return best state + history."""
    set_global_seed(cfg.seed)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-4)

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for batch in loader:
            table = batch["table"]
            start = batch["start"]
            hops = batch["hops"]
            mode = batch["mode"]
            target = batch["target"]

            if is_looped:
                out = model(table, start, num_steps=hops, mode=mode)
                logits = out.final_logits
            else:
                logits = model(table, start, hops=hops, mode=mode)

            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bsz = int(target.numel())
            running_loss += float(loss.item()) * bsz
            running_correct += int((logits.argmax(dim=-1) == target).sum().item())
            running_total += bsz

        scheduler.step()

        train_acc = running_correct / max(running_total, 1)
        train_loss = running_loss / max(running_total, 1)

        should_eval = epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs
        if should_eval:
            val_metrics = evaluate_model(model, val_ds, is_looped=is_looped)
            ood_metrics = evaluate_model(model, ood_ds, is_looped=is_looped)
            entry = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_acc": val_metrics["accuracy"],
                "ood_acc": ood_metrics["accuracy"],
            }
            if "intermediate_thought_accuracy" in ood_metrics:
                entry["ood_inter_thought_acc"] = ood_metrics["intermediate_thought_accuracy"]
            history.append(entry)

            if val_metrics["accuracy"] >= best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if verbose:
                extra = (
                    f" | OOD_inter_thought={ood_metrics['intermediate_thought_accuracy']:.3f}"
                    if "intermediate_thought_accuracy" in ood_metrics
                    else ""
                )
                print(
                    f"[{label}] ep={epoch:02d}/{cfg.epochs} | "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                    f"val_acc={val_metrics['accuracy']:.3f} | "
                    f"ood_acc(5-10h)={ood_metrics['accuracy']:.3f}{extra}",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    final_val = evaluate_model(model, val_ds, is_looped=is_looped)
    final_ood = evaluate_model(model, ood_ds, is_looped=is_looped)

    summary = {
        "label": label,
        "params": model.count_parameters(),
        "train_seconds": elapsed,
        "val": final_val,
        "ood": final_ood,
        "history": history,
    }
    return model, summary


@torch.no_grad()
def inspect_sample_thoughts(
    model: TinyLoopedThinker,
    dataset: PointerChasingDataset,
    num_examples: int = 3,
    target_hop: int = 8,
) -> list[dict[str, Any]]:
    """Decode step-by-step internal latent thoughts for selected OOD examples."""
    model.eval()
    examples: list[dict[str, Any]] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        if int(item["hops"].item()) != target_hop:
            continue
        table = item["table"].unsqueeze(0)
        start = item["start"].unsqueeze(0)
        hops = item["hops"].unsqueeze(0)
        mode = item["mode"].unsqueeze(0)
        traj = [int(x) for x in item["trajectory"].tolist()[: target_hop + 1]]

        out = model(table, start, num_steps=hops, mode=mode)
        probs = F.softmax(out.step_logits[0], dim=-1)  # [K, V]
        preds = probs.argmax(dim=-1).tolist()
        confs = [round(float(probs[t, p].item()), 3) for t, p in enumerate(preds)]

        examples.append(
            {
                "table": item["table"].tolist(),
                "start": int(item["start"].item()),
                "hops": target_hop,
                "true_trajectory": traj,
                "predicted_steps": preds,
                "step_confidences": confs,
                "final_correct": preds[-1] == traj[-1],
            }
        )
        if len(examples) >= num_examples:
            break
    return examples


def run_stage2_experiment(
    cfg: TrainConfig | None = None,
    root_dir: Path | str = ".",
) -> dict[str, Any]:
    """Run full Stage 2 comparative experiment and persist checkpoints + JSON report."""
    cfg = cfg or TrainConfig()
    root = Path(root_dir)
    ckpt_dir = root / "checkpoints"
    exp_dir = root / "experiments"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, ood_ds = build_disjoint_splits(
        num_nodes=cfg.num_nodes,
        train_size=cfg.train_size,
        val_size=cfg.val_size,
        ood_size=cfg.ood_size,
        train_hops=cfg.train_hops,
        ood_hops=cfg.ood_hops,
        mode=RULE_MODE_STANDARD,
        seed=cfg.seed,
    )

    print(
        f"=== Stage 2 Experiment ===\n"
        f"Splits (zero graph overlap): train={len(train_ds)} (hops {cfg.train_hops}), "
        f"val={len(val_ds)} (hops {cfg.train_hops}), ood={len(ood_ds)} (hops {cfg.ood_hops})",
        flush=True,
    )

    # 1. Our White-Box Tiny Looped Thinker (~35K params)
    set_global_seed(cfg.seed)
    looped_model = TinyLoopedThinker(
        num_nodes=cfg.num_nodes,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
    )
    looped_model, looped_summary = train_single_model(
        looped_model, train_ds, val_ds, ood_ds, cfg, is_looped=True, label="TinyLoopedThinker"
    )
    torch.save(
        {
            "model_state_dict": looped_model.state_dict(),
            "model_kwargs": {
                "num_nodes": cfg.num_nodes,
                "num_modes": looped_model.num_modes,
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "d_ff": cfg.d_ff,
            },
            "config": asdict(cfg),
            "summary": looped_summary,
        },
        ckpt_dir / "stage2_looped_thinker.pt",
    )

    # 2. Same-parameter 1-layer non-looped baseline (~36K params)
    set_global_seed(cfg.seed)
    base_1l = TinySinglePassBaseline(
        num_nodes=cfg.num_nodes,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        num_layers=1,
    )
    base_1l, base_1l_summary = train_single_model(
        base_1l, train_ds, val_ds, ood_ds, cfg, is_looped=False, label="Baseline-1L (same params)"
    )
    torch.save(
        {"model_state_dict": base_1l.state_dict(), "summary": base_1l_summary},
        ckpt_dir / "stage2_baseline_1L.pt",
    )

    # 3. Deeper 4-layer non-looped baseline (~136K params, ~3.9x bigger!)
    set_global_seed(cfg.seed)
    base_4l = TinySinglePassBaseline(
        num_nodes=cfg.num_nodes,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        num_layers=4,
    )
    base_4l, base_4l_summary = train_single_model(
        base_4l, train_ds, val_ds, ood_ds, cfg, is_looped=False, label="Baseline-4L (3.9x params)"
    )
    torch.save(
        {"model_state_dict": base_4l.state_dict(), "summary": base_4l_summary},
        ckpt_dir / "stage2_baseline_4L.pt",
    )

    sample_thoughts = inspect_sample_thoughts(looped_model, ood_ds, num_examples=3, target_hop=8)

    report = {
        "config": asdict(cfg),
        "results": {
            "tiny_looped_thinker": looped_summary,
            "baseline_1L": base_1l_summary,
            "baseline_4L": base_4l_summary,
        },
        "ood_8hop_thought_examples": sample_thoughts,
    }
    out_path = exp_dir / "stage2_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Stage 2 report to {out_path}", flush=True)
    return report


if __name__ == "__main__":
    run_stage2_experiment()
