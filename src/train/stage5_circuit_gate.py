"""Stage 5: Circuit-Gated Modular Fine-Tuning (Zero-Forgetting Dual-Rule Mastery).

Directly motivated by Stage 3 & Stage 4C's white-box discoveries:
  - Stage 3 showed standard rule lookup lives 100% in the Attention layer (Heads [0, 2, 3]),
    while the 128-neuron MLP layer is 100% idle reserve compute.
  - Stage 4C showed that after surgical FT, turning OFF the MLP on mode=0 instantly
    resurrected the old rule from 15.7% -> 82.7% (+67.0%), proving the old circuit was
    completely intact and only interfered with by unconditional MLP firing.

Solution: `CircuitGatedThinker` adds ONLY a tiny per-mode neuron gate (`4 x 128 = 512` params,
+1.45% overhead) modulating the MLP hidden neurons:
    hidden = GELU(fc1(ln2(x))) * mode_mlp_gate(mode)

Evaluates two rigorous settings (3 seeds each):
  - 5A-1 (Zero-Replay Surgical Gate): n_new=160 SHIFTED, n_old_replay=0!
         Locks Stage-3 core lookup circuit and sets mode-0 gate=0 (derived automatically
         from Stage 3's finding that mode=0 needs 0% MLP).
  - 5A-2 (Fully-Learned Continual Gate): exact same 4D dataset (300 new + 150 old),
         all gates initialized to 0 and learned purely by gradient descent (zero manual
         freezing of mode=0 gate!).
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

from src.models.whitebox_thinker import ThinkerOutput, TinyLoopedThinker
from src.tasks.pointer_chasing import (
    RULE_MODE_SHIFTED,
    RULE_MODE_STANDARD,
    PointerChasingDataset,
)
from src.train.stage2_train import evaluate_model, set_global_seed


class CircuitGatedThinker(nn.Module):
    """Wraps a pretrained TinyLoopedThinker with a 512-param per-mode MLP neuron gate."""

    def __init__(
        self,
        base_model: TinyLoopedThinker,
        init_gate_value: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = copy.deepcopy(base_model)
        self.num_nodes = self.base.num_nodes
        self.num_modes = self.base.num_modes
        self.d_model = self.base.d_model
        self.n_heads = self.base.n_heads
        self.d_ff = self.base.d_ff

        # Per-mode neuron circuit switch: only num_modes * d_ff = 512 extra params!
        self.mode_mlp_gate = nn.Embedding(self.num_modes, self.d_ff)
        nn.init.constant_(self.mode_mlp_gate.weight, init_gate_value)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        table: torch.Tensor,
        start: torch.Tensor,
        num_steps: int | torch.Tensor,
        mode: torch.Tensor | None = None,
    ) -> ThinkerOutput:
        bsz = table.shape[0]
        device = table.device
        if mode is None:
            mode = torch.zeros(bsz, dtype=torch.long, device=device)

        if isinstance(num_steps, int):
            max_steps = num_steps
            gather_steps = torch.full((bsz,), num_steps, dtype=torch.long, device=device)
        else:
            gather_steps = num_steps.to(device=device, dtype=torch.long)
            max_steps = int(gather_steps.max().item())

        context_tokens = self.base.encode_context(table, mode)  # [B, V+1, D]
        h_state = self.base.encode_initial_state(start)         # [B, 1, D]
        gate = self.mode_mlp_gate(mode).unsqueeze(1)            # [B, 1, d_ff]

        blk = self.base.think_block
        step_logits_list: list[torch.Tensor] = []
        state_history: list[torch.Tensor] = []

        for step in range(1, max_steps + 1):
            seq = torch.cat([context_tokens, h_state], dim=1)  # [B, V+2, D]

            # 1. Preserved Attention Lookup Circuit
            attn_out, _, _, _ = blk.attn(blk.ln1(seq), step=step)
            seq = seq + attn_out

            # 2. Mode-Gated MLP Computation Plugin
            mlp_h = F.gelu(blk.mlp.fc1(blk.ln2(seq))) * gate
            mlp_out = blk.mlp.fc2(mlp_h)
            seq = seq + mlp_out

            h_state = self.base.state_norm(seq[:, -1:, :])
            state_after = h_state.squeeze(1)
            logits_t = self.base.readout(state_after)
            step_logits_list.append(logits_t)
            state_history.append(state_after)

        step_logits = torch.stack(step_logits_list, dim=1)
        states_all = torch.stack(state_history, dim=1)
        batch_idx = torch.arange(bsz, device=device)
        target_idx = gather_steps - 1

        return ThinkerOutput(
            final_logits=step_logits[batch_idx, target_idx],
            step_logits=step_logits,
            final_state=states_all[batch_idx, target_idx],
        )


def train_circuit_gated(
    base_model: TinyLoopedThinker,
    train_dataset: torch.utils.data.Dataset,
    lock_mode0_gate: bool,
    new_mode: int,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> tuple[CircuitGatedThinker, int]:
    """Train CircuitGatedThinker locking Stage-3 attention/embeddings/readout and unlocking MLP + gate."""
    set_global_seed(seed)
    model = CircuitGatedThinker(base_model, init_gate_value=0.0)
    if lock_mode0_gate:
        with torch.no_grad():
            model.mode_mlp_gate.weight[0].zero_()
            model.mode_mlp_gate.weight[new_mode].fill_(1.0)

    # Freeze everything in `base` EXCEPT ln2 and mlp
    unlocked_prefixes = ("base.think_block.ln2.", "base.think_block.mlp.", "mode_mlp_gate.")
    trainable_params = 0
    for name, p in model.named_parameters():
        if name.startswith(unlocked_prefixes):
            p.requires_grad_(True)
            trainable_params += p.numel()
        else:
            p.requires_grad_(False)

    if lock_mode0_gate:
        # Mode 0 row of gate is frozen at 0.0 -> subtract d_ff from effective trainable params
        trainable_params -= model.d_ff

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)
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
            if lock_mode0_gate and model.mode_mlp_gate.weight.grad is not None:
                model.mode_mlp_gate.weight.grad[0].zero_()
            torch.nn.utils.clip_grad_norm_(opt_params, max_norm=1.0)
            optimizer.step()
            if lock_mode0_gate:
                with torch.no_grad():
                    model.mode_mlp_gate.weight[0].zero_()
        scheduler.step()

    model.eval()
    return model, trainable_params


def run_stage5_gate_experiment(
    checkpoint_path: str | Path = "checkpoints/stage2_looped_thinker.pt",
    output_path: str | Path = "experiments/stage5_circuit_gate_results.json",
    save_ckpt: str | Path = "checkpoints/stage5_circuit_gated_dual.pt",
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Run Stage 5A-1 (zero-replay) and 5A-2 (fully-learned gate) and persist results."""
    ckpt = torch.load(checkpoint_path, weights_only=False)
    base_model = TinyLoopedThinker(**ckpt["model_kwargs"])
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()

    v = base_model.num_nodes
    new_mode = RULE_MODE_SHIFTED

    # Strictly disjoint evaluation sets matching Stage 4D
    new_val_ds = PointerChasingDataset(
        num_samples=400, num_nodes=v, hop_choices=(1, 2, 3, 4),
        mode=new_mode, seed=5000 + new_mode * 100, prefer_permutations=True,
    )
    used_eval = set(new_val_ds.table_signatures)
    new_ood_ds = PointerChasingDataset(
        num_samples=400, num_nodes=v, hop_choices=(5, 6, 7, 8, 9, 10),
        mode=new_mode, seed=5100 + new_mode * 100, exclude_tables=used_eval, prefer_permutations=True,
    )
    used_eval |= new_ood_ds.table_signatures
    old_ood_ds = PointerChasingDataset(
        num_samples=400, num_nodes=v, hop_choices=(5, 6, 7, 8, 9, 10),
        mode=RULE_MODE_STANDARD, seed=5200 + new_mode * 100, exclude_tables=used_eval, prefer_permutations=True,
    )
    used_eval |= old_ood_ds.table_signatures
    new_20h_ds = PointerChasingDataset(
        num_samples=300, num_nodes=v, hop_choices=(20,),
        mode=new_mode, seed=9100, exclude_tables=used_eval, prefer_permutations=True,
    )
    old_20h_ds = PointerChasingDataset(
        num_samples=300, num_nodes=v, hop_choices=(20,),
        mode=RULE_MODE_STANDARD, seed=9200, exclude_tables=used_eval, prefer_permutations=True,
    )

    def _run_track(name: str, n_new: int, n_old: int, lock_m0: bool) -> tuple[dict[str, Any], CircuitGatedThinker]:
        runs: list[dict[str, Any]] = []
        first_model: CircuitGatedThinker | None = None
        for seed in seeds:
            new_tr = PointerChasingDataset(
                num_samples=n_new, num_nodes=v, hop_choices=(1, 2, 3, 4),
                mode=new_mode, seed=seed * 17 + new_mode, exclude_tables=used_eval,
            )
            if n_old > 0:
                old_tr = PointerChasingDataset(
                    num_samples=n_old, num_nodes=v, hop_choices=(1, 2, 3, 4),
                    mode=RULE_MODE_STANDARD, seed=seed * 31 + 7, exclude_tables=used_eval,
                )
                tr_ds: torch.utils.data.Dataset = ConcatDataset([new_tr, old_tr])
            else:
                tr_ds = new_tr

            t0 = time.perf_counter()
            m, n_trainable = train_circuit_gated(
                base_model, tr_ds, lock_mode0_gate=lock_m0, new_mode=new_mode, epochs=60, seed=seed
            )
            dt = round(time.perf_counter() - t0, 2)

            r_new_val = evaluate_model(m, new_val_ds, is_looped=True)
            r_new_ood = evaluate_model(m, new_ood_ds, is_looped=True)
            r_old_ood = evaluate_model(m, old_ood_ds, is_looped=True)
            r_new_20h = evaluate_model(m, new_20h_ds, is_looped=True)
            r_old_20h = evaluate_model(m, old_20h_ds, is_looped=True)

            g0_norm = round(float(m.mode_mlp_gate.weight[0].detach().abs().mean().item()), 4)
            g1_norm = round(float(m.mode_mlp_gate.weight[new_mode].detach().abs().mean().item()), 4)

            runs.append(
                {
                    "seed": seed,
                    "total_params": m.count_parameters(),
                    "trainable_params": n_trainable,
                    "seconds": dt,
                    "new_val_acc": r_new_val["accuracy"],
                    "new_ood_acc": r_new_ood["accuracy"],
                    "old_ood_acc": r_old_ood["accuracy"],
                    "new_20hop_acc": r_new_20h["accuracy"],
                    "old_20hop_acc": r_old_20h["accuracy"],
                    "gate_mode0_mean_abs": g0_norm,
                    "gate_mode1_mean_abs": g1_norm,
                }
            )
            if first_model is None:
                first_model = m

        def _ms(k: str) -> dict[str, float]:
            vals = [r[k] for r in runs]
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

        summary = {
            "track": name,
            "n_new_train": n_new,
            "n_old_replay": n_old,
            "lock_mode0_gate": lock_m0,
            "total_params": runs[0]["total_params"],
            "trainable_params": runs[0]["trainable_params"],
            "new_val_acc": _ms("new_val_acc"),
            "new_ood_acc": _ms("new_ood_acc"),
            "old_ood_acc": _ms("old_ood_acc"),
            "new_20hop_acc": _ms("new_20hop_acc"),
            "old_20hop_acc": _ms("old_20hop_acc"),
            "gate_mode0_mean_abs": _ms("gate_mode0_mean_abs"),
            "gate_mode1_mean_abs": _ms("gate_mode1_mean_abs"),
            "runs": runs,
        }
        print(
            f"[{name}] total_params={summary['total_params']:,} (trainable={summary['trainable_params']:,})\n"
            f"  New Val(1-4h)={summary['new_val_acc']['mean']:.4f}±{summary['new_val_acc']['std']:.4f} | "
            f"New OOD(5-10h)={summary['new_ood_acc']['mean']:.4f}±{summary['new_ood_acc']['std']:.4f} | "
            f"Old OOD(5-10h)={summary['old_ood_acc']['mean']:.4f}±{summary['old_ood_acc']['std']:.4f}\n"
            f"  20-Hop Stress: New={summary['new_20hop_acc']['mean']:.4f} | Old={summary['old_20hop_acc']['mean']:.4f} | "
            f"Gate |g0|={summary['gate_mode0_mean_abs']['mean']:.4f} vs |g1|={summary['gate_mode1_mean_abs']['mean']:.4f}",
            flush=True,
        )
        assert first_model is not None
        return summary, first_model

    print("=== Stage 5A: Circuit-Gated Modular Fine-Tuning ===", flush=True)
    res_zero_replay, best_zero_replay = _run_track(
        "5A-1_ZeroReplay_160new_0old", n_new=160, n_old=0, lock_m0=True
    )
    res_learned_gate, _ = _run_track(
        "5A-2_LearnedGate_300new_150old", n_new=300, n_old=150, lock_m0=False
    )

    Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_zero_replay.state_dict(),
            "base_model_kwargs": ckpt["model_kwargs"],
        },
        save_ckpt,
    )

    report = {
        "zero_replay_circuit_gate": res_zero_replay,
        "fully_learned_circuit_gate": res_learned_gate,
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Stage 5A results to {out_file}", flush=True)
    return report


if __name__ == "__main__":
    run_stage5_gate_experiment()
