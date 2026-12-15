"""Stage 5 unit test: verify CircuitGatedThinker preserves mode=0 bit-for-bit when mode-0 gate is locked."""

import torch

from src.models.whitebox_thinker import TinyLoopedThinker
from src.tasks.pointer_chasing import RULE_MODE_SHIFTED, PointerChasingDataset
from src.train.stage5_circuit_gate import CircuitGatedThinker, train_circuit_gated


def test_circuit_gate_exact_zero_forgetting_invariance():
    torch.manual_seed(0)
    base = TinyLoopedThinker(num_nodes=8, d_model=64, n_heads=4, d_ff=128)
    base.eval()

    ds_new = PointerChasingDataset(
        num_samples=32, num_nodes=8, hop_choices=(1, 2), mode=RULE_MODE_SHIFTED, seed=1
    )
    gated, n_train = train_circuit_gated(
        base, ds_new, lock_mode0_gate=True, new_mode=RULE_MODE_SHIFTED, epochs=3, batch_size=16, seed=2
    )
    assert gated.count_parameters() == base.count_parameters() + 512
    assert n_train == 16_576 + 128 + 384  # mlp + ln2 + 3 unlocked mode gate rows

    # Mode 0 gate row must remain identically 0.0
    assert torch.all(gated.mode_mlp_gate.weight[0] == 0.0)
    # Attention weights must remain identically equal to base
    assert torch.equal(gated.base.think_block.attn.w_q.weight, base.think_block.attn.w_q.weight)
    assert torch.equal(gated.base.readout.weight, base.readout.weight)
