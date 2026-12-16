"""v2-Stage 1 unit tests: tokenizer, zero-overlap persona dataset, strict causality, and CPU speed."""

import time
import torch
import torch.nn.functional as F

from src.v2.persona_dataset import (
    PersonaTextDataset,
    collate_persona_batch,
    generate_persona_splits,
)
from src.v2.persona_thinker import TinyPersonaThinker
from src.v2.tokenizer import CharTokenizer


def test_tokenizer_atomic_tags_and_roundtrip():
    sample = "<MEM>阿杰爱清汤面</MEM><USR>加班好累</USR><THINK>人格:共情安抚</THINK><REPLY>辛苦了</REPLY>"
    tok = CharTokenizer.fit([sample])
    tokens = tok.tokenize(sample)
    assert "<MEM>" in tokens and "</THINK>" in tokens and "<REPLY>" in tokens
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids, skip_special=True) == sample


def test_persona_splits_zero_prompt_overlap_and_balance():
    tr, va, te, tok = generate_persona_splits(train_size=400, val_size=80, test_size=80, seed=42)
    assert len(tr) == 400 and len(va) == 80 and len(te) == 80

    tr_keys = {(s.memory, s.user_text) for s in tr}
    va_keys = {(s.memory, s.user_text) for s in va}
    te_keys = {(s.memory, s.user_text) for s in te}
    assert tr_keys.isdisjoint(va_keys)
    assert tr_keys.isdisjoint(te_keys)
    assert va_keys.isdisjoint(te_keys)

    # Balanced across all 4 personas
    for split in (tr, va, te):
        counts = [sum(1 for s in split if s.persona_id == p) for p in range(4)]
        assert len(set(counts)) == 1, f"Expected balanced persona counts, got {counts}"

    assert tok.vocab_size > 100


def test_router_zero_future_leakage_and_steering_hooks():
    torch.manual_seed(0)
    tr, _, _, tok = generate_persona_splits(train_size=64, val_size=16, test_size=16, seed=7)
    ds = PersonaTextDataset(tr[:8], tok)
    batch = collate_persona_batch([ds[i] for i in range(4)], pad_id=tok.pad_id)

    model = TinyPersonaThinker(vocab_size=tok.vocab_size, d_model=96, n_heads=4, d_ff=256, num_loops=3, dropout=0.0)
    model.eval()

    inp_a = batch["input_ids"].clone()
    inp_b = batch["input_ids"].clone()
    pmask = batch["prompt_mask"]

    # Corrupt EVERY token AFTER the prompt prefix in inp_b
    inp_b[~pmask] = (inp_b[~pmask] + 13) % tok.vocab_size

    with torch.no_grad():
        out_a = model(inp_a, prompt_mask=pmask, record_trace=True)
        out_b = model(inp_b, prompt_mask=pmask, record_trace=True)

        # Autonomous persona router MUST be 100% invariant to future generated tokens!
        assert torch.allclose(out_a.persona_logits, out_b.persona_logits, atol=1e-6)
        assert torch.allclose(out_a.persona_probs, out_b.persona_probs, atol=1e-6)

        # Surgical persona override must change LM logits cleanly
        steer = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).expand(4, 4)
        out_steered = model(inp_a, prompt_mask=pmask, override_persona_probs=steer, record_trace=True)
        assert not torch.allclose(out_a.lm_logits, out_steered.lm_logits, atol=1e-4)

        # Neuron ablation must zero specified neurons across all loops
        out_abl = model(inp_a, prompt_mask=pmask, ablate_neurons=set(range(32)), record_trace=True)
        assert out_abl.trace is not None
        for mlp_h in out_abl.trace.loop_mlp_hidden:
            assert torch.all(mlp_h[:, :, :32] == 0.0)

        # End-to-end generation smoke test
        gen = model.generate_with_trace(tok, user_text="今天项目搞砸了好难受", memory_text="无", max_new_tokens=16)
        assert len(gen["autonomous_probs"]) == 4
        assert len(gen["top_trigger_chars"]) > 0


def test_v2_cpu_training_speed_benchmark():
    torch.manual_seed(42)
    tr, _, _, tok = generate_persona_splits(train_size=128, val_size=16, test_size=16, seed=42)
    ds = PersonaTextDataset(tr, tok)
    batch = collate_persona_batch([ds[i] for i in range(32)], pad_id=tok.pad_id)

    model = TinyPersonaThinker(vocab_size=tok.vocab_size, d_model=96, n_heads=4, d_ff=256, num_loops=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    t0 = time.perf_counter()
    losses = []
    for _ in range(5):
        out = model(batch["input_ids"], prompt_mask=batch["prompt_mask"])
        lm_loss = F.cross_entropy(out.lm_logits.reshape(-1, tok.vocab_size), batch["target_ids"].reshape(-1), ignore_index=-100)
        p_loss = F.cross_entropy(out.persona_logits, batch["persona_ids"])
        loss = lm_loss + 0.5 * p_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    dt = time.perf_counter() - t0

    assert losses[-1] < losses[0]
    print(
        f"\n[v2-Stage 1 Benchmark] vocab={tok.vocab_size}, params={model.count_parameters():,}, "
        f"seq={batch['input_ids'].shape[1]}, 5 steps (B=32): {dt:.2f}s ({dt/5:.3f}s/step) | "
        f"loss: {losses[0]:.3f} -> {losses[-1]:.3f}"
    )
