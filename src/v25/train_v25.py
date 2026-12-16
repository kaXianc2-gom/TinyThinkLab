"""v2.5 Training & Verification: 1M-param model with Mood Inertia, Sarcasm, Conflict Memory, & Clean Steering."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.v2.persona_dataset import PERSONA_NAMES
from src.v2.train_v2 import gate_diversity_loss
from src.v25.dataset_v25 import (
    V25Sample,
    V25TextDataset,
    collate_v25_batch,
    generate_v25_splits,
)
from src.v25.model_v25 import TinyPersonaThinkerV25


@dataclass
class V25TrainConfig:
    train_size: int = 1600
    val_size: int = 200
    test_size: int = 200
    d_model: int = 176
    n_heads: int = 4
    d_ff: int = 512
    num_loops: int = 2
    max_seq_len: int = 144
    dropout: float = 0.06
    batch_size: int = 64
    epochs: int = 12
    lr: float = 3.5e-3
    weight_decay: float = 1e-2
    seed: int = 42


@torch.no_grad()
def evaluate_v25_router(
    model: TinyPersonaThinkerV25,
    dataset: V25TextDataset,
    pad_id: int,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(
        dataset, batch_size=64, shuffle=False,
        collate_fn=lambda b: collate_v25_batch(b, pad_id=pad_id),
    )
    total_lm, total_tok, p_ok, p_tot = 0.0, 0, 0, 0
    for batch in loader:
        out = model(batch["input_ids"], prompt_mask=batch["prompt_mask"], prev_mood=batch["prev_moods"])
        tgt = batch["target_ids"]
        total_lm += float(F.cross_entropy(out.lm_logits.reshape(-1, model.vocab_size), tgt.reshape(-1), ignore_index=-100, reduction="sum").item())
        total_tok += int((tgt != -100).sum().item())
        p_ok += int((out.persona_logits.argmax(-1) == batch["persona_ids"]).sum().item())
        p_tot += int(batch["persona_ids"].numel())
    return {
        "lm_loss": round(total_lm / max(total_tok, 1), 4),
        "persona_acc": round(p_ok / max(p_tot, 1), 4),
    }


@torch.no_grad()
def evaluate_v25_capabilities(
    model: TinyPersonaThinkerV25,
    test_samples: list[V25Sample],
    tokenizer,
) -> dict[str, Any]:
    """Evaluate all 4 v2.5 capabilities + surgical Persona Steering on unseen test splits."""
    model.eval()

    by_cat: dict[str, list[V25Sample]] = {"direct": [], "sarcasm": [], "conflict_mem": [], "mood_ambiguous": []}
    for s in test_samples:
        by_cat[s.category].append(s)

    cat_metrics: dict[str, Any] = {}
    examples: dict[str, Any] = {}

    for cat, items in by_cat.items():
        sub = items[:16]
        p_ok, think_ok, fact_ok, alpha_vals = 0, 0, 0, []
        for s in sub:
            res = model.generate_with_trace(
                tokenizer, user_text=s.user_text, memory_text=s.memory, prev_mood=list(s.prev_mood)
            )
            exp_name = PERSONA_NAMES[s.persona_id]
            if res["autonomous_persona_id"] == s.persona_id:
                p_ok += 1
            if f"人格:{exp_name}" in res["think_text"]:
                think_ok += 1
            if s.key_fact and (s.key_fact in res["think_text"] or s.key_fact in res["reply_text"]):
                fact_ok += 1
            alpha_vals.append(res["mood_inertia_alpha"])
            if cat not in examples:
                examples[cat] = {"expected_persona": exp_name, "prev_mood": s.prev_mood, **res}

        n = max(len(sub), 1)
        m = {
            "count": len(sub),
            "autonomous_persona_acc": round(p_ok / n, 4),
            "think_persona_match": round(think_ok / n, 4),
            "mean_mood_inertia_alpha": round(float(np.mean(alpha_vals)), 4),
        }
        if cat == "conflict_mem":
            m["conflict_tradeoff_recall"] = round(fact_ok / n, 4)
        cat_metrics[cat] = m

    # Surgical Persona Steering on unseen mood-ambiguous + direct prompts!
    # Check BOTH neutral prompts (pure mood-driven steering) AND direct emotional prompts!
    def _run_steer(subset: list[V25Sample]) -> tuple[float, float, list[dict[str, Any]]]:
        tot, sw_think, ch_reply = 0, 0, 0
        ex_list: list[dict[str, Any]] = []
        for i, s in enumerate(subset):
            base = model.generate_with_trace(tokenizer, s.user_text, s.memory, prev_mood=list(s.prev_mood))
            orig_pid = base["autonomous_persona_id"]
            for tpid in range(4):
                if tpid == orig_pid:
                    continue
                st = model.generate_with_trace(
                    tokenizer, s.user_text, s.memory, prev_mood=list(s.prev_mood), override_persona_id=tpid
                )
                tot += 1
                tname = PERSONA_NAMES[tpid]
                if f"人格:{tname}" in st["think_text"]:
                    sw_think += 1
                if st["reply_text"] != base["reply_text"]:
                    ch_reply += 1
                if i == 0:
                    ex_list.append({
                        "user_text": s.user_text,
                        "orig_persona": base["autonomous_persona"],
                        "steered_to": tname,
                        "steered_think": st["think_text"],
                        "steered_reply": st["reply_text"],
                    })
        return round(sw_think / max(tot, 1), 4), round(ch_reply / max(tot, 1), 4), ex_list

    amb_think_sw, amb_rep_ch, amb_ex = _run_steer(by_cat["mood_ambiguous"][:6])
    dir_think_sw, dir_rep_ch, _ = _run_steer(by_cat["direct"][:4])

    return {
        "by_category": cat_metrics,
        "qualitative_examples": examples,
        "steering_ambiguous_think_switch_rate": amb_think_sw,
        "steering_ambiguous_reply_change_rate": amb_rep_ch,
        "steering_direct_think_switch_rate": dir_think_sw,
        "steering_direct_reply_change_rate": dir_rep_ch,
        "steering_showcase": amb_ex,
    }


def run_v25_training(cfg: V25TrainConfig | None = None, root_dir: str | Path = ".", verbose: bool = True) -> dict[str, Any]:
    cfg = cfg or V25TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    root = Path(root_dir)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    (root / "experiments").mkdir(parents=True, exist_ok=True)

    tr_s, va_s, te_s, tok = generate_v25_splits(
        train_size=cfg.train_size, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed
    )
    tr_ds = V25TextDataset(tr_s, tok, max_len=cfg.max_seq_len)
    va_ds = V25TextDataset(va_s, tok, max_len=cfg.max_seq_len)
    te_ds = V25TextDataset(te_s, tok, max_len=cfg.max_seq_len)

    model = TinyPersonaThinkerV25(
        vocab_size=tok.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        num_loops=cfg.num_loops,
        max_seq_len=cfg.max_seq_len,
        dropout=cfg.dropout,
    )

    if verbose:
        print(
            f"=== TinyThinkLab v2.5 (~1M Param White-Box Kernel) ===\n"
            f"Vocab={tok.vocab_size} | Params={model.count_parameters():,} | "
            f"Train={len(tr_ds)}, Val={len(va_ds)}, Test={len(te_ds)}",
            flush=True,
        )

    loader = DataLoader(
        tr_ds, batch_size=cfg.batch_size, shuffle=True,
        collate_fn=lambda b: collate_v25_batch(b, pad_id=tok.pad_id),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=2e-4)

    best_val = float("inf")
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        ep_lm, ep_p, nb = 0.0, 0.0, 0
        for batch in loader:
            out = model(batch["input_ids"], prompt_mask=batch["prompt_mask"], prev_mood=batch["prev_moods"])
            lm_loss = F.cross_entropy(out.lm_logits.reshape(-1, model.vocab_size), batch["target_ids"].reshape(-1), ignore_index=-100)
            p_loss = F.cross_entropy(out.persona_logits, batch["persona_ids"])
            div = gate_diversity_loss(model.persona_mlp_gates)
            loss = lm_loss + 1.0 * p_loss + 0.05 * div
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_lm += float(lm_loss.item())
            ep_p += float(p_loss.item())
            nb += 1
        sched.step()

        if ep == 1 or ep % 2 == 0 or ep == cfg.epochs:
            vm = evaluate_v25_router(model, va_ds, pad_id=tok.pad_id)
            history.append({"epoch": ep, "train_lm": round(ep_lm / nb, 4), "val_lm": vm["lm_loss"], "val_p_acc": vm["persona_acc"]})
            if vm["lm_loss"] < best_val:
                best_val = vm["lm_loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose:
                print(f"[v2.5-1M] ep={ep:02d}/{cfg.epochs} | train_lm={ep_lm/nb:.4f} | val_lm={vm['lm_loss']:.4f} | val_p_acc={vm['persona_acc']:.3f}", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    test_router = evaluate_v25_router(model, te_ds, pad_id=tok.pad_id)
    caps = evaluate_v25_capabilities(model, te_s, tok)

    if verbose:
        print(f"\n=== v2.5 Results ({elapsed}s, {model.count_parameters():,} params) ===", flush=True)
        print(f"  Overall Test Persona Acc: {test_router['persona_acc']:.4f} | Test LM Loss: {test_router['lm_loss']:.4f}", flush=True)
        for cat, m in caps["by_category"].items():
            print(f"  [{cat:14s}] persona_acc={m['autonomous_persona_acc']:.3f} | think_match={m['think_persona_match']:.3f} | mood_alpha={m['mean_mood_inertia_alpha']:.3f}", flush=True)
        print(
            f"  [Surgical Steering] Ambiguous <THINK> switch={caps['steering_ambiguous_think_switch_rate']:.4f} "
            f"(v2.0 was 0.1944!) | Direct <THINK> switch={caps['steering_direct_think_switch_rate']:.4f}",
            flush=True,
        )

    tok.save(root / "checkpoints/v25_tokenizer.json")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": {
                "vocab_size": tok.vocab_size,
                "num_personas": len(PERSONA_NAMES),
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "d_ff": cfg.d_ff,
                "num_loops": cfg.num_loops,
                "max_seq_len": cfg.max_seq_len,
                "dropout": cfg.dropout,
            },
        },
        root / "checkpoints/v25_persona_thinker_1M.pt",
    )

    report = {
        "params": model.count_parameters(),
        "vocab_size": tok.vocab_size,
        "train_seconds": elapsed,
        "history": history,
        "test_router": test_router,
        "capabilities": caps,
    }
    out_p = root / "experiments/v25_results.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    run_v25_training()
