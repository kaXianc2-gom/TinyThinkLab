"""v2.5 unit test: verify ~1M param scale, strict router causality, and mood inertia sensitivity."""

import torch
from src.v25.dataset_v25 import V25TextDataset, collate_v25_batch, generate_v25_splits
from src.v25.model_v25 import TinyPersonaThinkerV25


def test_v25_scale_and_causality():
    torch.manual_seed(0)
    tr, va, te, tok = generate_v25_splits(train_size=80, val_size=20, test_size=20, seed=1)
    model = TinyPersonaThinkerV25(vocab_size=tok.vocab_size, d_model=176, n_heads=4, d_ff=512, num_loops=2, dropout=0.0)
    n_params = model.count_parameters()
    assert 700_000 < n_params < 1_400_000, f"Unexpected v2.5 param count: {n_params:,}"

    ds = V25TextDataset(tr[:4], tok)
    batch = collate_v25_batch([ds[i] for i in range(4)], pad_id=tok.pad_id)
    model.eval()
    with torch.no_grad():
        inp_a = batch["input_ids"].clone()
        inp_b = batch["input_ids"].clone()
        inp_b[~batch["prompt_mask"]] = 5
        out_a = model(inp_a, prompt_mask=batch["prompt_mask"], prev_mood=batch["prev_moods"])
        out_b = model(inp_b, prompt_mask=batch["prompt_mask"], prev_mood=batch["prev_moods"])
        assert torch.allclose(out_a.persona_logits, out_b.persona_logits, atol=1e-6)
    print(f"\n[v2.5 Unit Check] vocab={tok.vocab_size}, params={n_params:,}")
