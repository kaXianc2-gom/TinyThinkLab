"""Quick CLI white-box chat tester for our trained 233K-param TinyPersonaThinker (v2.0)."""

from __future__ import annotations

import argparse
import torch

from src.v2.persona_dataset import PERSONA_NAMES
from src.v2.persona_thinker import TinyPersonaThinker
from src.v2.tokenizer import CharTokenizer


def load_v2_model(
    ckpt_path: str = "checkpoints/v2_persona_thinker.pt",
    tok_path: str = "checkpoints/v2_tokenizer.json",
) -> tuple[TinyPersonaThinker, CharTokenizer]:
    tok = CharTokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, weights_only=False)
    model = TinyPersonaThinker(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tok


def format_whitebox_reply(res: dict) -> str:
    probs_str = " | ".join(f"{k}:{v*100:.1f}%" for k, v in res["autonomous_probs"].items())
    triggers = ", ".join(f"'{c}'({w:.3f})" for c, w in res["top_trigger_chars"][:5])
    steer_note = f" [手术覆写 -> {res['active_persona']}]" if res["steered"] else ""
    return (
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"【外部记忆】{res['memory_text']}\n"
        f"【用户输入】{res['user_text']}\n"
        f"【自主情绪/人格】{res['autonomous_persona']}{steer_note}\n"
        f"  分布: {probs_str}\n"
        f"  触发关键词: {triggers}\n"
        f"  记忆注意力强度: {res['mem_attention_score']:.4f} | Top激活门控神经元: {res['top_active_gate_neurons']}\n"
        f"【内部思考链】{res['think_text']}\n"
        f"【模型回复】  {res['reply_text']}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with TinyPersonaThinker v2.0 (white-box).")
    parser.add_argument("--text", type=str, required=True, help="User input text in Chinese")
    parser.add_argument("--memory", type=str, default="无", help="Optional external memory card")
    parser.add_argument(
        "--steer",
        type=int,
        default=None,
        choices=[0, 1, 2, 3],
        help=f"Optional surgical persona override: {list(enumerate(PERSONA_NAMES))}",
    )
    args = parser.parse_args()

    model, tok = load_v2_model()
    res = model.generate_with_trace(
        tok, user_text=args.text, memory_text=args.memory, override_persona_id=args.steer
    )
    print(format_whitebox_reply(res))


if __name__ == "__main__":
    main()
