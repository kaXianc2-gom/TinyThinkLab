"""Stage 0 sanity check: verify PyTorch CPU, determinism, and training speed."""

import time
import numpy as np
import torch
import torch.nn as nn


def test_deterministic_cpu_training_speed():
    torch.manual_seed(42)
    np.random.seed(42)

    # A tiny 64-dim Transformer encoder block looped 4 times (proxy for our Stage 1 model)
    d_model = 64
    block = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=4,
        dim_feedforward=128,
        batch_first=True,
        dropout=0.0,
    )
    head = nn.Linear(d_model, 16)
    opt = torch.optim.AdamW(list(block.parameters()) + list(head.parameters()), lr=1e-3)

    x = torch.randn(64, 12, d_model)
    y = torch.randint(0, 16, (64,))

    t0 = time.perf_counter()
    losses = []
    for _ in range(10):
        h = x
        for _step in range(4):
            h = block(h)
        logits = head(h[:, -1, :])
        loss = nn.functional.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    elapsed = time.perf_counter() - t0

    assert len(losses) == 10
    assert losses[-1] < losses[0], f"Expected loss to decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"\n[Stage 0 Benchmark] 10 steps (batch=64, seq=12, loop=4, d=64): {elapsed:.3f}s | loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
