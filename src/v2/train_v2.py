"""v2-Stage 2 & 3: From-scratch training & white-box Persona Steering verification.

Trains `TinyPersonaThinker` (~233K params) completely from scratch on Chinese
multi-persona + external-memory + explicit chain-of-thought data, then evaluates:
  1. Autonomous persona accuracy on strictly unseen phrasings (no label given!).
  2. Explicit <THINK>...</THINK><REPLY>...</REPLY> format & reasoning consistency.
  3. On-demand external memory recall on held-out (person, fact) combinations.
  4. Surgical Persona Steering (v2-Stage 3): keeping user text 100% unchanged while
     overriding ONLY the internal persona circuit gate to test causal control over
     both <THINK> and <REPLY>.
"""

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

from src.v2.persona_dataset import (
    PERSONA_NAMES,
    PersonaDialogueSample,
    PersonaTextDataset,
    collate_persona_batch,
    generate_persona_splits,
)
from src.v2.persona_thinker import TinyPersonaThinker
from src.v2.tokenizer import CharTokenizer


@dataclass
class V2TrainConfig:
    train_size: int = 1920
    val_size: int = 240
    test_size: int = 240
    memory_ratio: float = 0.42
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 256
    num_loops: int = 2
    max_seq_len: int = 144
    dropout: float = 0.05
    batch_size: int = 64
    epochs: int = 18
    lr: float = 4e-3
    weight_decay: float = 1e-2
    persona_loss_weight: float = 1.0
    gate_diversity_weight: float = 0.05
    seed: int = 42


def gate_diversity_loss(gates: torch.Tensor) -> torch.Tensor:
    """Encourage each persona's MLP neuron gate vector to specialize distinctly."""
    normed = F.normalize(gates, p=2, dim=-1)  # [P, d_ff]
    sim = torch.matmul(normed, normed.t())    # [P, P]
    eye = torch.eye(sim.shape[0], device=sim.device)
    off_diag = sim * (1.0 - eye)
    return (off_diag ** 2).mean()


@torch.no_grad()
def evaluate_v2_loss_and_router(
    model: TinyPersonaThinker,
    dataset: PersonaTextDataset,
    pad_id: int,
    batch_size: int = 64,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_persona_batch(b, pad_id=pad_id),
    )
    total_lm = 0.0
    total_tokens = 0
    persona_correct = 0
    total_samples = 0

    for batch in loader:
        out = model(batch["input_ids"], prompt_mask=batch["prompt_mask"])
        targets = batch["target_ids"]
        valid = (targets != -100).sum().item()
        lm_loss = F.cross_entropy(
            out.lm_logits.reshape(-1, model.vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_lm += float(lm_loss.item())
        total_tokens += int(valid)

        preds = out.persona_logits.argmax(dim=-1)
        persona_correct += int((preds == batch["persona_ids"]).sum().item())
        total_samples += int(batch["persona_ids"].numel())

    return {
        "lm_loss": round(total_lm / max(total_tokens, 1), 4),
        "persona_acc": round(persona_correct / max(total_samples, 1), 4),
    }


@torch.no_grad()
def evaluate_v2_generation(
    model: TinyPersonaThinker,
    samples: list[PersonaDialogueSample],
    tokenizer: CharTokenizer,
    max_eval: int = 80,
) -> dict[str, Any]:
    """End-to-end autoregressive generation evaluation on strictly unseen prompts."""
    model.eval()
    subset = samples[:max_eval]

    auto_persona_ok = 0
    format_ok = 0
    think_persona_ok = 0
    mem_total = 0
    mem_think_recalled = 0
    mem_reply_recalled = 0
    qualitative: list[dict[str, Any]] = []

    seen_personas_in_qual: set[tuple[int, bool]] = set()

    for s in subset:
        res = model.generate_with_trace(tokenizer, user_text=s.user_text, memory_text=s.memory)
        expected_name = PERSONA_NAMES[s.persona_id]

        if res["autonomous_persona_id"] == s.persona_id:
            auto_persona_ok += 1
        if res["think_text"] and res["reply_text"] and "</THINK>" in res["raw_generated"]:
            format_ok += 1
        if f"人格:{expected_name}" in res["think_text"]:
            think_persona_ok += 1

        if s.has_memory and s.memory_entity:
            mem_total += 1
            if s.memory_entity in res["think_text"]:
                mem_think_recalled += 1
            if s.memory_entity in res["reply_text"]:
                mem_reply_recalled += 1

        # Collect 1 plain + 1 memory example per persona for transparent inspection
        tag = (s.persona_id, s.has_memory)
        if tag not in seen_personas_in_qual and len(qualitative) < 8:
            seen_personas_in_qual.add(tag)
            qualitative.append(
                {
                    "expected_persona": expected_name,
                    "expected_memory_entity": s.memory_entity,
                    **res,
                }
            )

    n = max(len(subset), 1)
    return {
        "evaluated_samples": len(subset),
        "autonomous_persona_acc": round(auto_persona_ok / n, 4),
        "structured_cot_format_rate": round(format_ok / n, 4),
        "think_chain_persona_match_rate": round(think_persona_ok / n, 4),
        "memory_samples": mem_total,
        "memory_recall_in_think_rate": round(mem_think_recalled / max(mem_total, 1), 4),
        "memory_recall_in_reply_rate": round(mem_reply_recalled / max(mem_total, 1), 4),
        "qualitative_examples": qualitative,
    }


@torch.no_grad()
def run_persona_steering_verification(
    model: TinyPersonaThinker,
    samples: list[PersonaDialogueSample],
    tokenizer: CharTokenizer,
    num_prompts: int = 24,
) -> dict[str, Any]:
    """v2-Stage 3: Surgical Persona Steering — keep input 100% identical, flip ONLY internal persona gate."""
    model.eval()
    # Select plain unseen prompts balanced across personas
    plain = [s for s in samples if not s.has_memory][:num_prompts]
    if not plain:
        plain = samples[:num_prompts]

    total_steers = 0
    think_switched = 0
    reply_changed = 0
    examples: list[dict[str, Any]] = []

    for idx, s in enumerate(plain):
        base_res = model.generate_with_trace(tokenizer, user_text=s.user_text, memory_text=s.memory)
        orig_pid = base_res["autonomous_persona_id"]

        for target_pid in range(len(PERSONA_NAMES)):
            if target_pid == orig_pid:
                continue
            steered = model.generate_with_trace(
                tokenizer,
                user_text=s.user_text,
                memory_text=s.memory,
                override_persona_id=target_pid,
            )
            total_steers += 1
            target_name = PERSONA_NAMES[target_pid]
            if f"人格:{target_name}" in steered["think_text"]:
                think_switched += 1
            if steered["reply_text"] != base_res["reply_text"]:
                reply_changed += 1

            if idx < 2:
                examples.append(
                    {
                        "user_text": s.user_text,
                        "original_autonomous_persona": base_res["autonomous_persona"],
                        "original_think": base_res["think_text"],
                        "original_reply": base_res["reply_text"],
                        "steered_to_persona": target_name,
                        "steered_think": steered["think_text"],
                        "steered_reply": steered["reply_text"],
                    }
                )

    # Also compute pairwise cosine similarity of learned persona MLP gates (white-box specialization check)
    g = F.normalize(model.persona_mlp_gates.detach(), p=2, dim=-1)
    cos_mat = torch.matmul(g, g.t()).cpu().numpy().round(3).tolist()

    return {
        "num_prompts": len(plain),
        "total_steering_trials": total_steers,
        "think_chain_persona_switch_rate": round(think_switched / max(total_steers, 1), 4),
        "reply_causal_change_rate": round(reply_changed / max(total_steers, 1), 4),
        "persona_gate_cosine_matrix": cos_mat,
        "steering_examples": examples,
    }


def run_v2_training(
    cfg: V2TrainConfig | None = None,
    root_dir: str | Path = ".",
    verbose: bool = True,
) -> dict[str, Any]:
    cfg = cfg or V2TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    root = Path(root_dir)
    ckpt_dir = root / "checkpoints"
    exp_dir = root / "experiments"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_samples, val_samples, test_samples, tokenizer = generate_persona_splits(
        train_size=cfg.train_size,
        val_size=cfg.val_size,
        test_size=cfg.test_size,
        memory_ratio=cfg.memory_ratio,
        seed=cfg.seed,
    )
    train_ds = PersonaTextDataset(train_samples, tokenizer, max_len=cfg.max_seq_len)
    val_ds = PersonaTextDataset(val_samples, tokenizer, max_len=cfg.max_seq_len)
    test_ds = PersonaTextDataset(test_samples, tokenizer, max_len=cfg.max_seq_len)

    model = TinyPersonaThinker(
        vocab_size=tokenizer.vocab_size,
        num_personas=len(PERSONA_NAMES),
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        num_loops=cfg.num_loops,
        max_seq_len=cfg.max_seq_len,
        dropout=cfg.dropout,
    )

    if verbose:
        print(
            f"=== TinyThinkLab v2.0 Training ===\n"
            f"Vocab={tokenizer.vocab_size} | Params={model.count_parameters():,} | "
            f"Splits: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} (zero prompt overlap)",
            flush=True,
        )

    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_persona_batch(b, pad_id=tokenizer.pad_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=2e-4)

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        ep_lm = 0.0
        ep_p = 0.0
        n_batches = 0

        for batch in loader:
            out = model(batch["input_ids"], prompt_mask=batch["prompt_mask"])
            lm_loss = F.cross_entropy(
                out.lm_logits.reshape(-1, model.vocab_size),
                batch["target_ids"].reshape(-1),
                ignore_index=-100,
            )
            p_loss = F.cross_entropy(out.persona_logits, batch["persona_ids"])
            div_loss = gate_diversity_loss(model.persona_mlp_gates)

            loss = lm_loss + cfg.persona_loss_weight * p_loss + cfg.gate_diversity_weight * div_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_lm += float(lm_loss.item())
            ep_p += float(p_loss.item())
            n_batches += 1

        scheduler.step()

        if epoch == 1 or epoch % 3 == 0 or epoch == cfg.epochs:
            val_metrics = evaluate_v2_loss_and_router(model, val_ds, pad_id=tokenizer.pad_id)
            entry = {
                "epoch": epoch,
                "train_lm_loss": round(ep_lm / max(n_batches, 1), 4),
                "train_persona_loss": round(ep_p / max(n_batches, 1), 4),
                "val_lm_loss": val_metrics["lm_loss"],
                "val_persona_acc": val_metrics["persona_acc"],
            }
            history.append(entry)
            if val_metrics["lm_loss"] < best_val_loss:
                best_val_loss = val_metrics["lm_loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose:
                print(
                    f"[v2-PersonaThinker] ep={epoch:02d}/{cfg.epochs} | "
                    f"train_lm={entry['train_lm_loss']:.4f} p_loss={entry['train_persona_loss']:.4f} | "
                    f"val_lm={val_metrics['lm_loss']:.4f} val_persona_acc={val_metrics['persona_acc']:.3f}",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    test_router = evaluate_v2_loss_and_router(model, test_ds, pad_id=tokenizer.pad_id)
    gen_eval = evaluate_v2_generation(model, test_samples, tokenizer, max_eval=min(48, len(test_samples)))
    steering_eval = run_persona_steering_verification(
        model, test_samples, tokenizer, num_prompts=min(12, len(test_samples))
    )

    if verbose:
        print(
            f"\n=== v2.0 Unseen Test Evaluation ({elapsed}s total train) ===\n"
            f"  Autonomous Persona Acc (test set): {test_router['persona_acc']:.4f} | Test LM Loss: {test_router['lm_loss']:.4f}\n"
            f"  Structured CoT Format Rate:        {gen_eval['structured_cot_format_rate']:.4f}\n"
            f"  <THINK> Persona Match Rate:        {gen_eval['think_chain_persona_match_rate']:.4f}\n"
            f"  External Memory Recall (Think):    {gen_eval['memory_recall_in_think_rate']:.4f} | "
            f"(Reply): {gen_eval['memory_recall_in_reply_rate']:.4f}\n"
            f"=== v2-Stage 3 Surgical Persona Steering ===\n"
            f"  Same input, flipped internal gate -> <THINK> persona switch: {steering_eval['think_chain_persona_switch_rate']:.4f} | "
            f"<REPLY> changed: {steering_eval['reply_causal_change_rate']:.4f}",
            flush=True,
        )

    tokenizer.save(ckpt_dir / "v2_tokenizer.json")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": {
                "vocab_size": tokenizer.vocab_size,
                "num_personas": len(PERSONA_NAMES),
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "d_ff": cfg.d_ff,
                "num_loops": cfg.num_loops,
                "max_seq_len": cfg.max_seq_len,
                "dropout": cfg.dropout,
            },
            "config": asdict(cfg),
        },
        ckpt_dir / "v2_persona_thinker.pt",
    )

    report = {
        "config": asdict(cfg),
        "vocab_size": tokenizer.vocab_size,
        "params": model.count_parameters(),
        "train_seconds": elapsed,
        "history": history,
        "test_router": test_router,
        "generation_eval": gen_eval,
        "persona_steering": steering_eval,
    }
    out_path = exp_dir / "v2_persona_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"Saved v2 report to {out_path}", flush=True)
    return report


if __name__ == "__main__":
    run_v2_training()
