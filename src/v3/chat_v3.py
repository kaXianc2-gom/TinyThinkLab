"""Interactive / CLI white-box chat tool for TinyThinkLab v3.0 (0.5B Backbone + White-Box Persona Brain)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.v3.calibration_data import PERSONA_NAMES
from src.v3.whitebox_persona_brain import DEFAULT_MODEL_ID, WhiteBoxPersonaBrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with TinyThinkLab v3.0 White-Box Autonomous Persona Brain.")
    parser.add_argument("--text", type=str, required=True, help="Free-form Chinese user message")
    parser.add_argument("--memory", action="append", default=[], help="Optional external memory note (repeatable)")
    parser.add_argument("--steer", type=int, default=None, choices=[0, 1, 2, 3], help=f"Optional persona override: {list(enumerate(PERSONA_NAMES))}")
    parser.add_argument("--strength", type=float, default=0.60, help="Residual-stream steering strength")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help="Backbone Hugging Face model id")
    args = parser.parse_args()

    addon = Path("checkpoints/v3_whitebox_persona_addon.pt")
    brain = WhiteBoxPersonaBrain(model_id=args.model, addon_path=addon if addon.exists() else None)
    if not addon.exists():
        brain.calibrate_and_save()

    for m in args.memory:
        brain.add_memory(m)

    res = brain.think_and_reply(
        args.text,
        override_persona_id=args.steer,
        steering_strength=args.strength,
    )
    probs_s = " | ".join(f"{k}:{v*100:.1f}%" for k, v in res["autonomous_probs"].items())
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"【用户输入】{res['user_text']}")
    print(f"【白盒自主情绪】{res['autonomous_persona']} (实际激活={res['active_persona']}, 惯性α={res['mood_inertia_alpha']:.3f})")
    print(f"  分布: {probs_s}")
    print(f"  残差引导层: {res['steering_layers']} (强度={res['steering_strength']})")
    print(f"  模糊检索记忆: {res['retrieved_memories']}")
    print(f"【内部思考链】\n{res['think_text']}")
    print(f"【最终回复】\n{res['reply_text']}")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ (耗时 {res['latency_seconds']}s)")


if __name__ == "__main__":
    main()
