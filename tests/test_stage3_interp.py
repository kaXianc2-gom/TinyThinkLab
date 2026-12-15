"""Stage 3 unit tests for white-box circuit discovery and counterfactual thought transplant."""

from pathlib import Path
import torch

from src.interp.circuit_analyzer import (
    analyze_attention_heads,
    analyze_mlp_neurons,
    collect_mean_baselines,
    run_stage3_analysis,
    run_thought_transplant,
)
from src.models.whitebox_thinker import TinyLoopedThinker
from src.tasks.pointer_chasing import PointerChasingDataset


def test_stage3_analyzer_components_smoke(tmp_path: Path):
    torch.manual_seed(0)
    model = TinyLoopedThinker(num_nodes=8, d_model=32, n_heads=4, d_ff=32)
    ckpt_path = tmp_path / "tiny.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": {
                "num_nodes": 8,
                "num_modes": 4,
                "d_model": 32,
                "n_heads": 4,
                "d_ff": 32,
            },
        },
        ckpt_path,
    )

    out_path = tmp_path / "circuit_map.json"
    report = run_stage3_analysis(
        checkpoint_path=ckpt_path,
        output_path=out_path,
        eval_samples=24,
        seed=11,
    )
    assert out_path.exists()
    assert len(report["attention_heads"]["head_profiles"]) == 4
    assert len(report["attention_heads"]["all_head_subsets"]) == 16
    assert len(report["mlp_neurons"]["ranked_neurons"]) == 32
    assert report["thought_transplant"]["num_pairs"] > 0
