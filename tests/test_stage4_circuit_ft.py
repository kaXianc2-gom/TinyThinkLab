"""Stage 4 unit tests: verify exact zero drift on locked core heads and exact random mask budget."""

import torch

from src.models.whitebox_thinker import TinyLoopedThinker
from src.tasks.pointer_chasing import RULE_MODE_SHIFTED, PointerChasingDataset
from src.train.stage4_circuit_ft import build_gradient_masks, finetune_with_masks


def test_surgical_mask_zero_drift_on_locked_heads():
    torch.manual_seed(0)
    base = TinyLoopedThinker(num_nodes=8, d_model=64, n_heads=4, d_ff=128)
    core_heads = [0, 2, 3]
    masks, n_train = build_gradient_masks(base, strategy="circuit_surgical", core_heads=core_heads)
    assert n_train == 21_056  # 4096 (Head 1) + 256 (mode_embed) + 128 (ln2) + 16576 (mlp)

    ds = PointerChasingDataset(num_samples=32, num_nodes=8, hop_choices=(1, 2), mode=RULE_MODE_SHIFTED, seed=5)
    ft = finetune_with_masks(base, ds, masks=masks, epochs=3, batch_size=16, lr=5e-3, seed=1)

    # 1. Locked embeddings, readout, ln1, state_norm must have LITERALLY ZERO drift
    for name in ("node_embed.weight", "slot_embed.weight", "readout.weight", "think_block.ln1.weight"):
        p_old = dict(base.named_parameters())[name]
        p_new = dict(ft.named_parameters())[name]
        assert torch.equal(p_old, p_new), f"Expected zero drift on {name}"

    # 2. Locked core heads [0, 2, 3] in w_q/w_k/w_v (rows) and w_o (cols) must have ZERO drift;
    #    unlocked backup Head 1 MUST change!
    d_head = base.d_model // base.n_heads
    for mat_name in ("w_q", "w_k", "w_v"):
        w_old = getattr(base.think_block.attn, mat_name).weight
        w_new = getattr(ft.think_block.attn, mat_name).weight
        for h in core_heads:
            assert torch.equal(w_old[h * d_head : (h + 1) * d_head, :], w_new[h * d_head : (h + 1) * d_head, :])
        assert not torch.equal(w_old[1 * d_head : 2 * d_head, :], w_new[1 * d_head : 2 * d_head, :])

    wo_old = base.think_block.attn.w_o.weight
    wo_new = ft.think_block.attn.w_o.weight
    for h in core_heads:
        assert torch.equal(wo_old[:, h * d_head : (h + 1) * d_head], wo_new[:, h * d_head : (h + 1) * d_head])
    assert not torch.equal(wo_old[:, 1 * d_head : 2 * d_head], wo_new[:, 1 * d_head : 2 * d_head])

    # 3. Unlocked MLP MUST change
    assert not torch.equal(base.think_block.mlp.fc1.weight, ft.think_block.mlp.fc1.weight)


def test_random_mask_matches_exact_surgical_budget():
    base = TinyLoopedThinker(num_nodes=8, d_model=64, n_heads=4, d_ff=128)
    _, n_surg = build_gradient_masks(base, strategy="circuit_surgical", core_heads=[0, 2, 3])
    _, n_rand = build_gradient_masks(base, strategy="random_mask_ft", core_heads=[0, 2, 3], seed=99)
    assert n_surg == n_rand
