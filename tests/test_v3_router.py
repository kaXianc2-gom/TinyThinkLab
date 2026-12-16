"""Unit tests for v3.0 white-box HiddenStateMoodRouter and EpisodicMemoryBank (fast, no backbone download)."""

import torch
from src.v3.whitebox_persona_brain import EpisodicMemoryBank, HiddenStateMoodRouter


def test_v3_mood_router_and_memory_bank():
    torch.manual_seed(0)
    router = HiddenStateMoodRouter(hidden_size=64, num_personas=4)
    h = torch.randn(2, 64)
    pm = torch.tensor([[0.85, 0.05, 0.05, 0.05], [0.05, 0.05, 0.85, 0.05]])
    logits, probs, alpha = router(h, pm)
    assert logits.shape == (2, 4)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.all((alpha > 0.0) & (alpha < 1.0))

    bank = EpisodicMemoryBank()
    v1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    v2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    bank.add("高三数学导数薄弱", v1)
    bank.add("橘猫爱吃冻干", v2)
    hits = bank.retrieve(torch.tensor([0.95, 0.05, 0.0, 0.0]), top_k=2, min_similarity=0.5)
    assert len(hits) == 1
    assert hits[0][0] == "高三数学导数薄弱"
