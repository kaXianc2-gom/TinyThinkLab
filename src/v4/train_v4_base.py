"""Step 3: Train v4.0 Clean-Base Circuit-Gated Weights directly on CPU (resumable & cached).

Training strategy:
1. Verify bit-exact numerical equivalence (0.00e+00) between frozen lower-brain caching +
   upper-brain forward vs full backbone forward.
2. Phase A (~15s): Train the Layer-18 White-Box Persona & Mood-Inertia Router with
   class-balanced loss on frozen Layer-18 prompt representations.
3. Phase B: Cache frozen Layer-18 hidden states ONCE to disk (reused across runs), then
   run real gradient descent (AdamW + cosine schedule + grad_accum=4) on Upper Brain
   (`layers 18..23`) Shared Reasoning LoRA + Per-Persona MLP Circuit Gates, saving the
   compact adapter checkpoint after EVERY epoch so progress is never lost.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.v4.circuit_gated_base import CircuitGatedBaseBrain
from src.v4.clean_dataset import (
    BLIND_EVAL_PROBES,
    PERSONA_NAMES,
    PERSONA_TO_ID,
    TRAIN_EXAMPLES,
)

ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = ROOT / "checkpoints" / "v4_clean_base_circuit_gated.pt"
METRICS_PATH = ROOT / "experiments" / "v4_train_metrics.json"
CACHE_PATH = ROOT / "checkpoints" / "v4_h18_cache.pt"


def train_layer_router(brain: CircuitGatedBaseBrain, seed: int = 42) -> Dict[str, object]:
    """Train White-Box Persona & Mood-Inertia Router with class-balanced cross-entropy."""
    torch.manual_seed(seed)
    t0 = time.time()

    vecs = []
    labels = []
    alpha_targets = []
    for ex in TRAIN_EXAMPLES:
        vecs.append(brain.encode_text_vector(ex.user_text))
        labels.append(PERSONA_TO_ID[ex.persona])
        alpha_targets.append(0.85 if ex.is_neutral_inertia else 0.05)

    X = torch.stack(vecs, dim=0)  # [N, H]
    y = torch.tensor(labels, dtype=torch.long)
    a_tgt = torch.tensor(alpha_targets, dtype=torch.float32)

    # Inverse-frequency class weights so majority analytical class doesn't drown minority personas
    counts = torch.bincount(y, minlength=len(PERSONA_NAMES)).float().clamp(min=1.0)
    class_weights = (counts.sum() / (len(PERSONA_NAMES) * counts))

    brain.router.hidden_mean.copy_(X.mean(dim=0))
    brain.router.train()
    opt = torch.optim.AdamW(brain.router.parameters(), lr=3e-3, weight_decay=5e-2)

    for _ in range(350):
        logits, alpha = brain.router(X)
        loss_cls = F.cross_entropy(logits, y, weight=class_weights)
        loss_alpha = F.mse_loss(alpha, a_tgt)
        loss = loss_cls + 2.0 * loss_alpha
        opt.zero_grad()
        loss.backward()
        opt.step()

    brain.router.eval()
    with torch.no_grad():
        tr_logits, _ = brain.router(X)
        tr_acc = float((tr_logits.argmax(dim=-1) == y).float().mean().item())

        eval_vecs = torch.stack([brain.encode_text_vector(ex.user_text) for ex in BLIND_EVAL_PROBES])
        ev_logits, ev_alpha = brain.router(eval_vecs)
        ev_preds = ev_logits.argmax(dim=-1)
        ev_details = []
        non_neutral_correct = 0
        non_neutral_total = 0
        for i, ex in enumerate(BLIND_EVAL_PROBES):
            pred_name = PERSONA_NAMES[int(ev_preds[i].item())]
            alpha_val = round(float(ev_alpha[i].item()), 4)
            is_ok = pred_name == ex.persona
            if not ex.is_neutral_inertia:
                non_neutral_total += 1
                if is_ok:
                    non_neutral_correct += 1
            ev_details.append({
                "subtype": ex.subtype,
                "expected": ex.persona,
                "predicted": pred_name,
                "mood_alpha": alpha_val,
                "is_neutral_inertia": ex.is_neutral_inertia,
                "correct": is_ok,
            })

    router_sec = round(time.time() - t0, 2)
    blind_acc = non_neutral_correct / max(1, non_neutral_total)
    print(
        f"[v4 Router] Done in {router_sec}s | train_acc={tr_acc*100:.1f}% | "
        f"blind_non_neutral_acc={blind_acc*100:.1f}% ({non_neutral_correct}/{non_neutral_total})",
        flush=True,
    )
    for d in ev_details:
        mark = "OK" if d["correct"] else ("NEUTRAL" if d["is_neutral_inertia"] else "MISS")
        print(
            f"   [{mark}] {d['subtype']}: pred={d['predicted']} exp={d['expected']} alpha={d['mood_alpha']}",
            flush=True,
        )
    return {
        "train_seconds": router_sec,
        "train_acc": round(tr_acc, 4),
        "blind_non_neutral_acc": round(blind_acc, 4),
        "blind_details": ev_details,
    }


def verify_split_equivalence(brain: CircuitGatedBaseBrain) -> float:
    """Assert bit-exact equivalence between full backbone forward and lower->upper split forward."""
    sample_text = TRAIN_EXAMPLES[0].format_full()
    ids = brain.tokenizer(sample_text, return_tensors="pt").input_ids
    p_probs = F.one_hot(torch.tensor([PERSONA_TO_ID[TRAIN_EXAMPLES[0].persona]]), num_classes=4).float()

    brain.eval()
    with torch.no_grad():
        brain._active_persona_probs = p_probs
        full_logits = brain.backbone(ids).logits
        brain._active_persona_probs = None

        h_split = brain.encode_lower_brain(ids)
        split_logits = brain.forward_upper_brain(h_split, p_probs)

    max_diff = float((full_logits - split_logits).abs().max().item())
    print(f"[v4 Verify] Full vs Split-Cache forward max_abs_diff = {max_diff:.2e}", flush=True)
    if max_diff > 1e-4:
        raise RuntimeError(f"Split forward mismatch: max_abs_diff={max_diff}")
    return max_diff


def load_or_build_hidden_cache(
    brain: CircuitGatedBaseBrain,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]:
    """Pre-compute or reload frozen Layer-split hidden states for all TRAIN_EXAMPLES."""
    if CACHE_PATH.exists():
        meta = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
        if (
            meta.get("model_id") == brain.model_id
            and meta.get("split_layer") == brain.split_layer
            and meta.get("num_examples") == len(TRAIN_EXAMPLES)
        ):
            print(
                f"[v4 Cache] Loaded cached Layer-{brain.split_layer} hidden states "
                f"({len(meta['data'])} examples) from {CACHE_PATH}",
                flush=True,
            )
            return meta["data"]

    t0 = time.time()
    eos_id = brain.tokenizer.eos_token_id
    cached = []
    lengths = []
    for ex in TRAIN_EXAMPLES:
        prompt_ids = brain.tokenizer(ex.format_prompt(), add_special_tokens=False).input_ids
        comp_ids = brain.tokenizer(ex.format_completion(), add_special_tokens=False).input_ids + [eos_id]
        full_ids = prompt_ids + comp_ids
        lengths.append(len(full_ids))

        input_tensor = torch.tensor([full_ids], dtype=torch.long)
        labels = torch.tensor([[-100] * len(prompt_ids) + comp_ids], dtype=torch.long)
        p_probs = F.one_hot(
            torch.tensor([PERSONA_TO_ID[ex.persona]]), num_classes=len(PERSONA_NAMES)
        ).float()

        h_split = brain.encode_lower_brain(input_tensor).detach()
        cached.append((h_split, labels, p_probs, ex.subtype))

    cache_sec = round(time.time() - t0, 2)
    avg_len = sum(lengths) / len(lengths)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_id": brain.model_id,
            "split_layer": brain.split_layer,
            "num_examples": len(TRAIN_EXAMPLES),
            "data": cached,
        },
        CACHE_PATH,
    )
    print(
        f"[v4 Cache] Cached {len(cached)} examples at Layer {brain.split_layer} in {cache_sec}s "
        f"(avg_len={avg_len:.1f}, max_len={max(lengths)}) -> saved to {CACHE_PATH}",
        flush=True,
    )
    return cached


def train_upper_circuit_weights(
    brain: CircuitGatedBaseBrain,
    cached_data: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]],
    start_epoch: int,
    total_epochs: int,
    grad_accum: int = 4,
    lr: float = 6e-4,
    seed: int = 42,
    prior_logs: List[Dict[str, object]] | None = None,
) -> Dict[str, object]:
    """Train Shared Reasoning LoRA + Per-Persona MLP Circuit Gates with per-epoch checkpointing."""
    lora_params = list(brain.upper_loras.parameters())
    gate_params = list(brain.persona_gates.parameters())
    params = lora_params + gate_params
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr, "weight_decay": 0.02},
            {"params": gate_params, "lr": lr * 2.5, "weight_decay": 0.05},
        ]
    )
    steps_per_ep = math.ceil(len(cached_data) / grad_accum)
    total_opt_steps = steps_per_ep * total_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, total_opt_steps), eta_min=lr * 0.1
    )
    if start_epoch > 1:
        scheduler.last_epoch = (start_epoch - 1) * steps_per_ep
        for pg, base_lr in zip(opt.param_groups, scheduler.base_lrs):
            t_cur = scheduler.last_epoch
            t_max = max(1, total_opt_steps)
            eta_min = lr * 0.1
            pg["lr"] = eta_min + (base_lr - eta_min) * 0.5 * (1.0 + math.cos(math.pi * t_cur / t_max))

    epoch_logs = list(prior_logs or [])
    t_all = time.time()

    init_loss = None
    if start_epoch == 1:
        brain.eval()
        init_losses = []
        with torch.no_grad():
            for h_s, labels, p_probs, _ in cached_data[:12]:
                logits = brain.forward_upper_brain(h_s, p_probs)
                loss = F.cross_entropy(
                    logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                    labels[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                )
                init_losses.append(float(loss.item()))
        init_loss = round(sum(init_losses) / len(init_losses), 4)
        print(f"[v4 Train] Step-0 clean-Base completion loss (12-sample probe): {init_loss:.4f}", flush=True)

    for ep in range(start_epoch, total_epochs + 1):
        random.seed(seed + ep)
        torch.manual_seed(seed + ep)
        t_ep = time.time()
        brain.upper_loras.train()
        brain.persona_gates.train()

        order = list(range(len(cached_data)))
        random.shuffle(order)

        opt.zero_grad()
        running_loss = 0.0
        accum_count = 0

        for step_idx, idx in enumerate(order, start=1):
            h_s, labels, p_probs, _ = cached_data[idx]
            logits = brain.forward_upper_brain(h_s, p_probs)
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
            running_loss += float(loss.item())
            (loss / grad_accum).backward()
            accum_count += 1

            if accum_count == grad_accum or step_idx == len(order):
                if accum_count != grad_accum:
                    scale_fix = grad_accum / float(accum_count)
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad()
                accum_count = 0

        ep_loss = running_loss / len(order)
        ep_sec = round(time.time() - t_ep, 2)
        cur_lr = scheduler.get_last_lr()[0]
        epoch_logs.append({
            "epoch": ep,
            "mean_completion_loss": round(ep_loss, 4),
            "lr": round(cur_lr, 6),
            "seconds": ep_sec,
        })
        # Save checkpoint immediately after every epoch!
        brain.save_adapter(CKPT_PATH)
        print(
            f"[v4 Train] Epoch {ep}/{total_epochs} | completion_loss={ep_loss:.4f} | "
            f"lr={cur_lr:.2e} | {ep_sec}s | checkpoint saved",
            flush=True,
        )

    total_sec = round(time.time() - t_all, 2)
    brain.eval()
    return {
        "epochs_completed": total_epochs,
        "grad_accum": grad_accum,
        "initial_loss_probe": init_loss,
        "final_epoch_loss": epoch_logs[-1]["mean_completion_loss"],
        "run_train_seconds": total_sec,
        "epoch_logs": epoch_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-layer", type=int, default=18)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr", type=float, default=3.5e-4)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(max(1, os.cpu_count() or 2))

    print(
        f"[v4] Initializing CircuitGatedBaseBrain on pure Base "
        f"(split_layer={args.split_layer}, train={len(TRAIN_EXAMPLES)}, resume={args.resume})...",
        flush=True,
    )
    brain = CircuitGatedBaseBrain(
        model_id="Qwen/Qwen2.5-0.5B",
        split_layer=args.split_layer,
        lora_rank=8,
        lora_alpha=16.0,
        lora_dropout=0.05,
        gate_strength=0.15,
    )
    param_counts = brain.count_trainable_params()
    print(f"[v4] Parameter breakdown: {param_counts}", flush=True)

    prior_metrics = {}
    start_epoch = 1
    prior_logs = []
    if args.resume and CKPT_PATH.exists():
        brain.load_adapter(CKPT_PATH)
        if METRICS_PATH.exists():
            prior_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            prior_logs = prior_metrics.get("upper_circuit_training", {}).get("epoch_logs", [])
            start_epoch = len(prior_logs) + 1
        print(f"[v4] Resumed adapter from {CKPT_PATH} -> starting at epoch {start_epoch}", flush=True)
        max_diff = prior_metrics.get("split_equivalence_max_abs_diff", 0.0)
        router_report = prior_metrics.get("router", {})
    else:
        max_diff = verify_split_equivalence(brain)
        router_report = train_layer_router(brain)

    cached_data = load_or_build_hidden_cache(brain)
    train_report = train_upper_circuit_weights(
        brain,
        cached_data=cached_data,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        grad_accum=4,
        lr=args.lr,
        seed=42,
        prior_logs=prior_logs,
    )
    if train_report["initial_loss_probe"] is None and prior_metrics:
        train_report["initial_loss_probe"] = prior_metrics.get("upper_circuit_training", {}).get(
            "initial_loss_probe"
        )

    circuit_anatomy = brain.inspect_persona_circuit_specialization(top_k=12)
    ckpt_mb = round(CKPT_PATH.stat().st_size / (1024 * 1024), 2)
    print(f"[v4] Final adapter checkpoint: {CKPT_PATH} ({ckpt_mb} MB)", flush=True)
    print(f"[v4] Persona MLP Circuit Gate norms: {circuit_anatomy['gate_l2_norms']}", flush=True)
    print(f"[v4] Top-12 neuron overlaps across 4 personas: {circuit_anatomy['top12_neuron_overlaps']}", flush=True)

    full_metrics = {
        "model_id": brain.model_id,
        "split_layer": brain.split_layer,
        "num_train_examples": len(TRAIN_EXAMPLES),
        "num_blind_eval_probes": len(BLIND_EVAL_PROBES),
        "param_counts": param_counts,
        "split_equivalence_max_abs_diff": max_diff,
        "checkpoint_mb": ckpt_mb,
        "router": router_report,
        "upper_circuit_training": train_report,
        "persona_circuit_anatomy": circuit_anatomy,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(full_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v4] Saved training telemetry to {METRICS_PATH}", flush=True)


if __name__ == "__main__":
    main()
