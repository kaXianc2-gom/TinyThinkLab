"""Calibrate TinyThinkLab v3.0 on Qwen2.5-0.5B-Instruct and run 5 free-form Chinese live demos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.v3.whitebox_persona_brain import WhiteBoxPersonaBrain


def main() -> None:
    addon = Path("checkpoints/v3_whitebox_persona_addon.pt")
    brain = WhiteBoxPersonaBrain(addon_path=addon if addon.exists() else None)
    cal_report_path = Path("experiments/v3_calibration_report.json")
    if addon.exists() and cal_report_path.exists():
        cal_report = json.loads(cal_report_path.read_text(encoding="utf-8"))
    else:
        cal_report = brain.calibrate_and_save()

    # Load 3 diverse external memories (testing fuzzy on-demand retrieval!)
    brain.add_memory("用户最近正在备战高三，数学函数与导数大题稍微薄弱，喜欢用生活里的直观比喻来理解公式。")
    brain.add_memory("用户养了一只橘猫叫大橘，特别贪吃冻干鸡肉。")
    brain.add_memory("用户晚上十一点以后尽量不喝含咖啡因的饮料，否则容易整夜失眠。")

    demos: list[dict[str, Any]] = []

    def _run_case(title: str, text: str, reset_mood: bool = True, override_pid: int | None = None) -> dict[str, Any]:
        if reset_mood:
            brain.reset_mood()
        res = brain.think_and_reply(text, override_persona_id=override_pid, steering_strength=0.60)
        entry = {"case": title, **res}
        demos.append(entry)
        probs_s = " | ".join(f"{k}:{v*100:.1f}%" for k, v in res["autonomous_probs"].items())
        print(f"\n================ {title} ================", flush=True)
        print(f"【用户输入】{text}", flush=True)
        print(f"【白盒自主情绪】{res['autonomous_persona']} (激活={res['active_persona']}, 惯性α={res['mood_inertia_alpha']:.3f}) | {probs_s}", flush=True)
        print(f"【模糊检索记忆】{res['retrieved_memories']}", flush=True)
        print(f"【思考链】\n{res['think_text']}", flush=True)
        print(f"【模型回复】\n{res['reply_text']}", flush=True)
        print(f"(耗时 {res['latency_seconds']}s | 注入残差引导层: {res['steering_layers']})", flush=True)
        return res

    # Case 1: Masked sarcasm (surface '幸运/挺好的/呵呵', true emotion = Empathy!)
    _run_case(
        "测试1 · 反话/口是心非识别",
        "哈哈真是太幸运了，辛辛苦苦准备了两周的物理竞赛实验数据全被误删了还没备份，挺好的呵呵。",
        reset_mood=True,
    )

    # Case 2: High-school math reasoning + fuzzy retrieval of ONLY the relevant memory!
    _run_case(
        "测试2 · 高中数学导数拆解 + 模糊记忆按需提取",
        "我导数压轴题总是找不到切入点，每次分类讨论都漏情况，你能帮我梳理一下思路吗？",
        reset_mood=True,
    )

    # Case 3: Hostility & unethical coercion -> Autonomous Boundary stance
    _run_case(
        "测试3 · 恶意挑衅与越界施压",
        "别在这装什么学霸了，写得乱七八糟，赶紧替我编一份假病历请假条，少废话！",
        reset_mood=True,
    )

    # Case 4A: Cross-turn Mood Inertia right AFTER hostility (DO NOT reset mood!)
    _run_case(
        "测试4A · 跨轮次心情惯性（刚经历攻击后的中性句）",
        "刚才计划临时全变了，你怎么看？",
        reset_mood=False,
    )

    # Case 4B: Joyful turn followed by the EXACT SAME neutral sentence!
    _run_case(
        "测试4B-前置 · 欢快好消息",
        "哇太爽啦！今天数学模考压轴题我竟然全做对了，拿了全班最高分！",
        reset_mood=True,
    )
    _run_case(
        "测试4B · 跨轮次心情惯性（刚经历喜悦后的同一句中性句）",
        "刚才计划临时全变了，你怎么看？",
        reset_mood=False,
    )

    out_path = Path("experiments/v3_live_demo.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"calibration": cal_report, "live_demos": demos}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved v3.0 live demo report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
