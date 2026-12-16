"""v2-Stage 2 smoke test: verify training, checkpoint reload, generation eval, and steering."""

from pathlib import Path
import torch

from src.v2.persona_thinker import TinyPersonaThinker
from src.v2.tokenizer import CharTokenizer
from src.v2.train_v2 import V2TrainConfig, run_v2_training


def test_v2_training_and_steering_smoke(tmp_path: Path):
    cfg = V2TrainConfig(
        train_size=64,
        val_size=16,
        test_size=16,
        d_model=48,
        n_heads=4,
        d_ff=96,
        num_loops=2,
        batch_size=32,
        epochs=2,
        seed=11,
    )
    report = run_v2_training(cfg=cfg, root_dir=tmp_path, verbose=False)
    assert (tmp_path / "checkpoints" / "v2_persona_thinker.pt").exists()
    assert (tmp_path / "checkpoints" / "v2_tokenizer.json").exists()
    assert (tmp_path / "experiments" / "v2_persona_results.json").exists()
    assert report["persona_steering"]["total_steering_trials"] > 0

    tok = CharTokenizer.load(tmp_path / "checkpoints" / "v2_tokenizer.json")
    ckpt = torch.load(tmp_path / "checkpoints" / "v2_persona_thinker.pt", weights_only=False)
    reloaded = TinyPersonaThinker(**ckpt["model_kwargs"])
    reloaded.load_state_dict(ckpt["model_state_dict"])
    res = reloaded.generate_with_trace(tok, user_text="今天考试考砸了好难受", memory_text="无", max_new_tokens=20)
    assert len(res["autonomous_probs"]) == 4
