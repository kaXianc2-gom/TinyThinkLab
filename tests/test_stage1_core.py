"""Stage 1 comprehensive unit tests: task integrity, white-box decomposition, and causal hooks."""

import numpy as np
import torch

from src.models.whitebox_thinker import (
    CircuitIntervention,
    TinyLoopedThinker,
    TinySinglePassBaseline,
)
from src.tasks.pointer_chasing import (
    RULE_MODE_PARITY,
    RULE_MODE_SHIFTED,
    RULE_MODE_STANDARD,
    build_disjoint_splits,
    compute_trajectory,
)


def test_rule_modes_trajectories():
    table = np.array([3, 0, 5, 1, 7, 2, 4, 6], dtype=np.int64)
    # Standard: 0 -> 3 -> 1 -> 0
    assert compute_trajectory(table, 0, 3, RULE_MODE_STANDARD) == [0, 3, 1, 0]
    # Shifted: s -> (table[s] + 1) % 8
    # 0 -> (3+1)=4 -> (7+1)%8=0 -> (3+1)=4
    assert compute_trajectory(table, 0, 3, RULE_MODE_SHIFTED) == [0, 4, 0, 4]
    # Parity: even -> table[s], odd -> (table[s] + 1) % 8
    # 0 (even) -> 3 (odd) -> (table[3]+1)=2 (even) -> table[2]=5
    assert compute_trajectory(table, 0, 3, RULE_MODE_PARITY) == [0, 3, 2, 5]


def test_disjoint_splits_zero_graph_leakage():
    train_ds, val_ds, ood_ds = build_disjoint_splits(
        num_nodes=8,
        train_size=400,
        val_size=100,
        ood_size=100,
        train_hops=(1, 2, 3, 4),
        ood_hops=(5, 6, 7, 8),
        seed=123,
    )
    assert len(train_ds) == 400
    assert len(val_ds) == 100
    assert len(ood_ds) == 100

    # Zero transition-table overlap across all three splits
    assert train_ds.table_signatures.isdisjoint(val_ds.table_signatures)
    assert train_ds.table_signatures.isdisjoint(ood_ds.table_signatures)
    assert val_ds.table_signatures.isdisjoint(ood_ds.table_signatures)

    # Verify hop distributions
    assert set(train_ds.hops.tolist()).issubset({1, 2, 3, 4})
    assert set(ood_ds.hops.tolist()).issubset({5, 6, 7, 8})


def test_whitebox_head_decomposition_exactness():
    """Verify sum of individual head_contribs exactly equals total attention output."""
    torch.manual_seed(7)
    model = TinyLoopedThinker(num_nodes=8, d_model=64, n_heads=4, d_ff=128)
    x = torch.randn(4, 10, 64)

    attn_out, attn_probs, head_out, head_contribs = model.think_block.attn(
        x, step=1, record_trace=True
    )
    assert attn_probs.shape == (4, 4, 10, 10)
    assert head_out.shape == (4, 4, 10, 16)
    assert head_contribs.shape == (4, 4, 10, 64)

    # Attention probabilities sum to 1 along key axis
    assert torch.allclose(attn_probs.sum(dim=-1), torch.ones_like(attn_probs.sum(dim=-1)), atol=1e-5)
    # Sum of decomposed head contributions must match W_o(concat(heads))
    reconstructed = head_contribs.sum(dim=1)
    assert torch.allclose(reconstructed, attn_out, atol=1e-5)


def test_looped_thinker_traces_and_grad_attribution():
    torch.manual_seed(0)
    model = TinyLoopedThinker(num_nodes=8, d_model=64, n_heads=4, d_ff=128)
    n_params = model.count_parameters()
    assert 20_000 < n_params < 60_000, f"Unexpected tiny param count: {n_params}"

    table = torch.randint(0, 8, (6, 8))
    start = torch.randint(0, 8, (6,))
    hops = torch.tensor([1, 2, 3, 4, 2, 4])
    targets = torch.randint(0, 8, (6,))

    out = model(table, start, num_steps=hops, record_trace=True, retain_grad_traces=True)
    assert out.final_logits.shape == (6, 8)
    assert out.step_logits.shape == (6, 4, 8)
    assert len(out.traces) == 4

    loss = torch.nn.functional.cross_entropy(out.final_logits, targets)
    loss.backward()

    # Every recorded step trace must have valid gradients for attribution in Stage 3
    for tr in out.traces:
        assert tr.head_outputs.grad is not None
        assert tr.head_contribs.grad is not None
        assert tr.mlp_hidden.grad is not None


def test_causal_ablation_and_activation_patching():
    torch.manual_seed(42)
    model = TinyLoopedThinker(num_nodes=8, d_model=64, n_heads=4, d_ff=128)
    model.eval()

    table_a = torch.randint(0, 8, (4, 8))
    start_a = torch.randint(0, 8, (4,))
    table_b = torch.randint(0, 8, (4, 8))
    start_b = torch.randint(0, 8, (4,))

    with torch.no_grad():
        clean_a = model(table_a, start_a, num_steps=3, record_trace=True)
        clean_b = model(table_b, start_b, num_steps=3, record_trace=True)

        # 1. Ablate heads {0, 1} only at step 2
        iv_head = CircuitIntervention(ablate_heads={0, 1}, active_steps={2})
        abl_head = model(table_a, start_a, num_steps=3, intervention=iv_head, record_trace=True)
        # Step 1 must be identical; step 2 must differ and heads 0, 1 must be zeroed
        assert torch.allclose(clean_a.step_logits[:, 0], abl_head.step_logits[:, 0], atol=1e-6)
        assert not torch.allclose(clean_a.step_logits[:, 1], abl_head.step_logits[:, 1], atol=1e-4)
        assert torch.all(abl_head.traces[1].head_outputs[:, 0] == 0.0)
        assert torch.all(abl_head.traces[1].head_outputs[:, 1] == 0.0)

        # 2. Ablate MLP neurons {0..15} globally
        iv_mlp = CircuitIntervention(ablate_neurons=set(range(16)))
        abl_mlp = model(table_a, start_a, num_steps=3, intervention=iv_mlp, record_trace=True)
        assert torch.all(abl_mlp.traces[0].mlp_hidden[:, :, :16] == 0.0)
        assert not torch.allclose(clean_a.final_logits, abl_mlp.final_logits, atol=1e-4)

        # 3. Activation patching: patch state after step 1 from A into B
        iv_patch = CircuitIntervention(patch_state_after={1: clean_a.traces[0].state_after})
        patched_b = model(table_b, start_b, num_steps=3, intervention=iv_patch, record_trace=True)
        assert torch.allclose(patched_b.traces[0].state_after, clean_a.traces[0].state_after, atol=1e-6)
        assert not torch.allclose(patched_b.final_logits, clean_b.final_logits, atol=1e-4)


def test_single_pass_baseline_forward_backward():
    torch.manual_seed(1)
    baseline = TinySinglePassBaseline(num_nodes=8, d_model=64, n_heads=4, d_ff=128, num_layers=1)
    table = torch.randint(0, 8, (8, 8))
    start = torch.randint(0, 8, (8,))
    hops = torch.randint(1, 5, (8,))
    targets = torch.randint(0, 8, (8,))

    logits = baseline(table, start, hops)
    assert logits.shape == (8, 8)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()
    print(
        f"\n[Stage 1 Summary] LoopedThinker params={TinyLoopedThinker().count_parameters():,}, "
        f"SinglePassBaseline(1L) params={baseline.count_parameters():,}"
    )
