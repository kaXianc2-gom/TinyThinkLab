"""Unit tests for v4.0 Clean-Base Circuit-Gated Fine-Tuning."""
from __future__ import annotations

from pathlib import Path

import torch

from src.v4.circuit_gated_base import (
    LoRAAdapter,
    PersonaMLPCircuitGate,
    WhiteBoxPersonaGateRouter,
)
from src.v4.clean_dataset import (
    BLIND_EVAL_PROBES,
    PERSONA_NAMES,
    TRAIN_EXAMPLES,
    parse_structured_output,
    verify_disjointness,
)

ROOT = Path(__file__).resolve().parents[1]

RLHF_CLICHES = [
    "阿里云",
    "通义千问",
    "作为AI",
    "作为一个人工智能",
    "遵守相关的法律法规",
    "请随时告诉我",
]


def test_clean_dataset_disjoint_and_zero_cliches():
    verify_disjointness()
    assert len(TRAIN_EXAMPLES) >= 60
    assert len(BLIND_EVAL_PROBES) == 10
    for ex in TRAIN_EXAMPLES:
        assert ex.persona in PERSONA_NAMES
        combined = ex.thought + "\n" + ex.reply
        for cliche in RLHF_CLICHES:
            assert cliche not in combined, f"RLHF cliche {cliche!r} leaked into training example: {ex.user_text}"


def test_parse_structured_output():
    raw = (
        "情绪判断：理性剖析\n"
        "要点：17 × 6 = 102，不是 112。\n"
        "[/思考]\n"
        "[回复]\n"
        "不对，17 × 6 等于 102，不是 112。\n"
        "[/回复]"
    )
    parsed = parse_structured_output(raw)
    assert parsed["format_valid"] is True
    assert parsed["declared_persona"] == "理性剖析"
    assert "102" in parsed["thought"]
    assert "102" in parsed["reply"]


def test_lora_and_circuit_gate_identity_init_and_grad():
    x = torch.randn(2, 5, 32)
    lora = LoRAAdapter(32, 32, rank=4, lora_alpha=8.0, dropout=0.0)
    assert torch.allclose(lora(x), torch.zeros_like(x), atol=1e-7)

    gate = PersonaMLPCircuitGate(num_personas=4, intermediate_size=32, gate_strength=0.5)
    p = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    out = gate(x, p)
    # Exact identity at step 0
    assert torch.allclose(out, x, atol=1e-7)

    # Non-zero gate_table produces persona-specific scaling & gradients
    gate.gate_table.data[0].fill_(1.0)
    gate.gate_table.data[3].fill_(-1.0)
    out2 = gate(x, p)
    assert not torch.allclose(out2[0], out2[1])
    out2.sum().backward()
    assert gate.gate_table.grad is not None
    assert gate.gate_table.grad[0].abs().sum() > 0
    assert gate.gate_table.grad[1].abs().sum() == 0  # persona 1 not active in batch!


def test_whitebox_persona_router_shapes():
    router = WhiteBoxPersonaGateRouter(hidden_size=64, num_personas=4)
    h = torch.randn(3, 64)
    logits, alpha = router(h)
    assert logits.shape == (3, 4)
    assert alpha.shape == (3,)
    assert torch.all((alpha > 0.0) & (alpha < 1.0))


def test_2k_corpus_builder_disjoint_and_clean():
    from src.v4.corpus_builder import build_clean_corpus_2k

    corpus = build_clean_corpus_2k(seed=2026)
    assert len(corpus) >= 1800
    blind_texts = {ex.user_text.strip() for ex in BLIND_EVAL_PROBES}
    counts = {p: 0 for p in PERSONA_NAMES}
    for ex in corpus:
        assert ex.user_text.strip() not in blind_texts
        counts[ex.persona] += 1
        combined = ex.thought + "\n" + ex.reply
        for cliche in RLHF_CLICHES:
            assert cliche not in combined
    for p, c in counts.items():
        assert c >= 250, f"Persona {p} under-represented: {c}"


def test_colab_notebook_valid_and_ast_clean():
    import ast
    import json

    nb_path = ROOT / "notebooks" / "TinyThinkLab_v4_Colab_T4.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 8
    for c in code_cells:
        ast.parse("".join(c["source"]))

