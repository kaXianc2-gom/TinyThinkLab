"""Stage 2 smoke tests: verify training loop, checkpoint persistence, and latent thought decoding."""

from pathlib import Path
import torch

from src.models.whitebox_thinker import TinyLoopedThinker
from src.train.stage2_train import TrainConfig, inspect_sample_thoughts, run_stage2_experiment
from src.tasks.pointer_chasing import build_disjoint_splits


def test_stage2_pipeline_smoke(tmp_path: Path):
    cfg = TrainConfig(
        train_size=128,
        val_size=64,
        ood_size=64,
        batch_size=32,
        epochs=2,
        ood_hops=(5, 6, 8),
        seed=7,
    )
    report = run_stage2_experiment(cfg=cfg, root_dir=tmp_path)

    assert (tmp_path / "checkpoints" / "stage2_looped_thinker.pt").exists()
    assert (tmp_path / "experiments" / "stage2_results.json").exists()

    looped_res = report["results"]["tiny_looped_thinker"]
    assert 0.0 <= looped_res["val"]["accuracy"] <= 1.0
    assert "intermediate_thought_accuracy" in looped_res["ood"]
    assert len(report["ood_8hop_thought_examples"]) >= 1

    # Verify saved checkpoint reloads cleanly
    ckpt = torch.load(tmp_path / "checkpoints" / "stage2_looped_thinker.pt", weights_only=False)
    reloaded = TinyLoopedThinker(**ckpt["model_kwargs"])
    reloaded.load_state_dict(ckpt["model_state_dict"])

    _, _, ood_ds = build_disjoint_splits(
        train_size=16, val_size=16, ood_size=32, ood_hops=(8,), seed=99
    )
    thoughts = inspect_sample_thoughts(reloaded, ood_ds, num_examples=2, target_hop=8)
    assert len(thoughts) == 2
    assert len(thoughts[0]["predicted_steps"]) == 8
