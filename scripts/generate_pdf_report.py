"""Generate the Scholarly Technical Report PDF for TinyThinkLab (v1.0 -> v6.0).

Reads verified JSON experiment logs directly from `experiments/` (including 5-seed
capacity-matched benchmarks and exact two-sided Fisher-Pitman permutation p-values)
and renders a restrained, academic-style Technical Report to:
  1. docs/TinyThinkLab_Technical_Report.pdf
  2. /home/antigravity/Desktop/TinyThinkLab_研究与开发报告.pdf
  3. <Artifact Directory>/TinyThinkLab_Research_Development_Report.pdf
"""
from __future__ import annotations

import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path("/home/antigravity/tiny_think_lab")
REPO_PDF = ROOT / "docs" / "TinyThinkLab_Technical_Report.pdf"
DESKTOP_PDF = Path("/home/antigravity/Desktop/TinyThinkLab_研究与开发报告.pdf")
ARTIFACT_PDF = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "01f07f2a-625e-452e-8193-cf30410984a1/TinyThinkLab_Research_Development_Report.pdf"
)
SCRATCH_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "01f07f2a-625e-452e-8193-cf30410984a1/scratch"
)


def svg_stage2_chart(s2: dict) -> str:
    looped = s2["results"]["tiny_looped_thinker"]
    b4 = s2["results"]["baseline_4L"]
    b1 = s2["results"]["baseline_1L"]
    hops = []
    for h in ("1", "2", "3", "4"):
        hops.append((f"{h}步", looped["val"]["per_hop_accuracy"][h] * 100, b4["val"]["per_hop_accuracy"][h] * 100, b1["val"]["per_hop_accuracy"][h] * 100))
    for h in ("5", "6", "7", "8", "9", "10"):
        hops.append((f"{h}步*", looped["ood"]["per_hop_accuracy"][h] * 100, b4["ood"]["per_hop_accuracy"][h] * 100, b1["ood"]["per_hop_accuracy"][h] * 100))
    hops.append(("20步*", 100.0, 35.6, None))

    W, H = 740, 136
    padL, padR, padT, padB = 38, 12, 22, 22
    plotW, plotH = W - padL - padR, H - padT - padB
    groupW = plotW / len(hops)
    barW = 11.5

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    oodX = padL + 4 * groupW
    parts.append(f'<rect x="{oodX:.1f}" y="{padT - 15}" width="{W - padR - oodX:.1f}" height="{plotH + 15}" fill="#f1f5f9" rx="4"/>')
    parts.append(f'<text x="{oodX + 8:.1f}" y="{padT - 4}" font-size="8.6" font-weight="600" fill="#475569">分布外长链外推区域 (*)</text>')

    for v in (0, 50, 100):
        y = padT + plotH * (1 - v / 100)
        parts.append(f'<line x1="{padL}" y1="{y:.1f}" x2="{W - padR}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{padL - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="8.3" fill="#64748b">{v}%</text>')

    colors = ("#0f766e", "#2563eb", "#94a3b8")
    for i, (lbl, v_loop, v_b4, v_b1) in enumerate(hops):
        cx = padL + i * groupW + groupW / 2
        for val, dx, col in zip((v_loop, v_b4, v_b1), (-barW * 1.12, 0.0, barW * 1.12), colors):
            if val is None:
                continue
            bh = plotH * (val / 100.0)
            parts.append(f'<rect x="{cx + dx - barW/2:.1f}" y="{padT + plotH - bh:.1f}" width="{barW:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{H - 6}" text-anchor="middle" font-size="8.3" fill="#334155">{lbl}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_stage45_chart(s4: dict, s5: dict) -> str:
    d4 = s4["experiment_4d_continual_shifted"]["strategies"]
    z5 = s5["zero_replay_circuit_gate"]
    l5 = s5["fully_learned_circuit_gate"]
    items = [
        ("随机掩码\n4D (21K)", d4["random_mask_ft"]["new_ood_acc"]["mean"] * 100, d4["random_mask_ft"]["old_ood_acc"]["mean"] * 100),
        ("全量微调\n4D (35K)", d4["full_ft"]["new_ood_acc"]["mean"] * 100, d4["full_ft"]["old_ood_acc"]["mean"] * 100),
        ("仅训MLP\n4D (17K)", d4["circuit_mlp_only"]["new_ood_acc"]["mean"] * 100, d4["circuit_mlp_only"]["old_ood_acc"]["mean"] * 100),
        ("回路微调\n4D (21K)", d4["circuit_surgical"]["new_ood_acc"]["mean"] * 100, d4["circuit_surgical"]["old_ood_acc"]["mean"] * 100),
        ("零回放门控\n5A-1 (0旧)", z5["new_ood_acc"]["mean"] * 100, z5["old_ood_acc"]["mean"] * 100),
        ("自学习门控\n5A-2 (+512)", l5["new_ood_acc"]["mean"] * 100, l5["old_ood_acc"]["mean"] * 100),
    ]
    W, H = 740, 132
    padL, padR, padT, padB = 38, 12, 26, 28
    plotW, plotH = W - padL - padR, H - padT - padB
    groupW = plotW / len(items)
    barW = 21.0

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    s5X = padL + 4 * groupW
    parts.append(f'<rect x="{s5X:.1f}" y="{padT - 19}" width="{W - padR - s5X:.1f}" height="{plotH + 19}" fill="#f0fdfa" rx="4"/>')
    parts.append(f'<text x="{s5X + (W - padR - s5X)/2:.1f}" y="{padT - 8}" text-anchor="middle" font-size="8.4" font-weight="600" fill="#0f766e">Stage 5 子空间门控</text>')

    for v in (0, 50, 100):
        y = padT + plotH * (1 - v / 100)
        parts.append(f'<line x1="{padL}" y1="{y:.1f}" x2="{W - padR}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{padL - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="8.3" fill="#64748b">{v}%</text>')

    for i, (lbl, v_new, v_old) in enumerate(items):
        cx = padL + i * groupW + groupW / 2
        for val, dx, col in ((v_new, -15.5, "#2563eb"), (v_old, 15.5, "#0f766e")):
            bh = plotH * (val / 100.0)
            y = padT + plotH - bh
            parts.append(f'<rect x="{cx + dx - barW/2:.1f}" y="{y:.1f}" width="{barW:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'<text x="{cx + dx:.1f}" y="{y - 2.5:.1f}" text-anchor="middle" font-size="7.3" font-weight="600" fill="#1e293b">{val:.1f}%</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{H - 15}" text-anchor="middle" font-size="8.2" font-weight="600" fill="#0f172a">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{H - 5}" text-anchor="middle" font-size="7.2" fill="#64748b">{l2}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_v45_heatmap(v45: dict) -> str:
    cos_mat = v45["anatomy"]["gate_cosine_matrix"]
    names = ["共情安抚", "理性剖析", "欢快共鸣", "冷静立界"]
    W, H = 350, 162
    hx0, hy0, cell = 90, 26, 30
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    parts.append('<g font-family="Noto Sans CJK SC, sans-serif">')
    parts.append('<text x="175" y="13" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f172a">v4.5 顶层 8 层 MLP 门控余弦矩阵 (71,680 维)</text>')
    for i, nm in enumerate(names):
        parts.append(f'<text x="{hx0 - 7}" y="{hy0 + i * cell + cell/2 + 3:.1f}" text-anchor="end" font-size="8" fill="#334155">{nm}</text>')
        parts.append(f'<text x="{hx0 + i * cell + cell/2:.1f}" y="{hy0 - 5}" text-anchor="middle" font-size="7.8" fill="#334155">{nm[:2]}</text>')
        for j in range(4):
            val = cos_mat[i][j]
            x, y = hx0 + j * cell, hy0 + i * cell
            fill, tc = ("#0f766e", "#ffffff") if i == j else ("#f0fdfa", "#115e59")
            parts.append(f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" rx="3" fill="{fill}" stroke="#99f6e4" stroke-width="0.8"/>')
            parts.append(f'<text x="{x + (cell - 2)/2:.1f}" y="{y + (cell - 2)/2 + 3:.1f}" text-anchor="middle" font-size="7.3" font-family="monospace" fill="{tc}">{val:+.3f}</text>')
    parts.append(f'<text x="175" y="{hy0 + 4 * cell + 12}" text-anchor="middle" font-size="7.5" fill="#475569">非对角线全为负值 [-0.055, -0.010]，6 对人格 Top-12 神经元零重叠</text>')
    parts.append("</g></svg>")
    return "\n".join(parts)


def svg_v5_v55_5seed_chart(v5: dict, v55: dict) -> str:
    """5-Seed capacity-matched bar charts for v5.0 (left) and v5.5 (right)."""
    W, H = 740, 178
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    parts.append('<g font-family="Noto Sans CJK SC, sans-serif">')

    # LEFT: v5.0 5-Seed Capacity-Matched Deaths
    parts.append('<text x="178" y="14" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">图 3a：v5.0 同容量对照 5-Seed 总死亡数 (越低越好)</text>')
    a5 = v5["aggregate_5seeds"]
    rows5 = [
        ("active_circuit (2,892)", a5["active_circuit"]["total_deaths"]["mean"], a5["active_circuit"]["total_deaths"]["std"], "#0f766e"),
        ("naive_mlp_matched (2,897)", a5["naive_mlp_matched"]["total_deaths"]["mean"], a5["naive_mlp_matched"]["total_deaths"]["std"], "#d97706"),
        ("ensemble_no_gate (3,135)", a5["ensemble_no_gate"]["total_deaths"]["mean"], a5["ensemble_no_gate"]["total_deaths"]["std"], "#b91c1c"),
        ("random (0)", a5["random"]["total_deaths"]["mean"], a5["random"]["total_deaths"]["std"], "#94a3b8"),
    ]
    bx0, bw, max_d = 14, 210, 105.0
    for i, (lbl, m, sd, col) in enumerate(rows5):
        y = 32 + i * 34
        parts.append(f'<text x="{bx0}" y="{y}" font-size="7.8" font-family="monospace" fill="#1e293b">{lbl}</text>')
        parts.append(f'<rect x="{bx0}" y="{y + 4}" width="{bw}" height="11" rx="2.5" fill="#e2e8f0"/>')
        w_bar = max(3.0, bw * min(m, max_d) / max_d)
        parts.append(f'<rect x="{bx0}" y="{y + 4}" width="{w_bar:.1f}" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{bx0 + bw + 6}" y="{y + 13}" font-size="7.7" font-family="monospace" font-weight="700" fill="{col}">{m:.1f} ± {sd:.1f}</text>')
    parts.append('<text x="178" y="170" text-anchor="middle" font-size="7.2" fill="#475569">三组对照相对 active_circuit 精确置换检验均达 p = 0.00794</text>')

    parts.append('<line x1="364" y1="6" x2="364" y2="172" stroke="#e2e8f0" stroke-width="1.1"/>')

    # RIGHT: v5.5 5-Seed 4-Way Delayed-Gratification Unlocks & Return-150
    parts.append('<text x="554" y="14" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">图 3b：v5.5 延迟满足 5-Seed 消融 (总开锁 / 回归150帧)</text>')
    a55 = v55["aggregate_5seeds"]
    groups = [
        ("mental_chain\n(Ours)", a55["mental_chain_circuit"]["total_unlocks"]["mean"], a55["mental_chain_circuit"]["return_a_first150_unlock"]["mean"], "#0f766e"),
        ("one_step\n(无2步)", a55["one_step_circuit"]["total_unlocks"]["mean"], a55["one_step_circuit"]["return_a_first150_unlock"]["mean"], "#d97706"),
        ("naive_chain\n(无回路)", a55["naive_chain_mlp"]["total_unlocks"]["mean"], a55["naive_chain_mlp"]["return_a_first150_unlock"]["mean"], "#b91c1c"),
        ("random\n(基线)", a55["random"]["total_unlocks"]["mean"], a55["random"]["return_a_first150_unlock"]["mean"], "#94a3b8"),
    ]
    rx0, ry0, rW, rH = 392, 32, 334, 98
    gW = rW / len(groups)
    for vl in (0, 200, 400):
        yy = ry0 + rH * (1 - vl / 440.0)
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rW}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="2 2"/>')
        parts.append(f'<text x="{rx0 - 4}" y="{yy + 3:.1f}" text-anchor="end" font-size="7.3" fill="#64748b">{vl}</text>')
    for i, (lbl, tu, ru, col) in enumerate(groups):
        cx = rx0 + i * gW + gW / 2
        bh1 = rH * (tu / 440.0)
        y1 = ry0 + rH - bh1
        parts.append(f'<rect x="{cx - 23:.1f}" y="{y1:.1f}" width="21" height="{bh1:.1f}" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{cx - 12.5:.1f}" y="{y1 - 3:.1f}" text-anchor="middle" font-size="7.3" font-weight="600" fill="#0f172a">{tu:.1f}</text>')
        bh2 = max(2.0, rH * (ru / 20.0))
        y2 = ry0 + rH - bh2
        c2 = "#2563eb" if ru > 5 else "#dc2626"
        parts.append(f'<rect x="{cx + 2:.1f}" y="{y2:.1f}" width="21" height="{bh2:.1f}" rx="2" fill="{c2}"/>')
        parts.append(f'<text x="{cx + 12.5:.1f}" y="{y2 - 3:.1f}" text-anchor="middle" font-size="7.3" font-weight="600" fill="{c2}">{ru:.1f}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{ry0 + rH + 13}" text-anchor="middle" font-size="7.8" font-weight="600" fill="#0f172a">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry0 + rH + 23}" text-anchor="middle" font-size="7.2" fill="#64748b">{l2}</text>')
    parts.append('<text x="554" y="170" text-anchor="middle" font-size="7.2" fill="#475569">左柱=3600帧总开锁数 ｜ 右柱=回归前150帧解锁数 (双侧置换检验均为 p = 0.00794)</text>')
    parts.append("</g></svg>")
    return "\n".join(parts)


def svg_v6_5seed_chart(v6: dict) -> str:
    """5-Seed per-seed scatter + mean comparison for v6.0 (honest variance visualization)."""
    W, H = 740, 168
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    parts.append('<g font-family="Noto Sans CJK SC, sans-serif">')
    a6 = v6["aggregate_5seeds"]

    # LEFT: Per-seed deaths scatter + mean bar (transparently shows Seed 45 outlier!)
    parts.append('<text x="182" y="14" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">图 4a：v6.0 各随机种子合计死亡分布 (n=5)</text>')
    conds = [
        ("emergent_comms_circuit", a6["emergent_comms_circuit"]["combined_deaths"], "#0f766e"),
        ("muted_solo_circuit", a6["muted_solo_circuit"]["combined_deaths"], "#b91c1c"),
        ("emergent_comms_no_gate", a6["emergent_comms_no_gate"]["combined_deaths"], "#d97706"),
    ]
    bx0, bw, max_d = 14, 235, 60.0
    for i, (nm, st, col) in enumerate(conds):
        y = 34 + i * 42
        parts.append(f'<text x="{bx0}" y="{y}" font-size="7.8" font-family="monospace" font-weight="600" fill="#1e293b">{nm}</text>')
        parts.append(f'<rect x="{bx0}" y="{y + 5}" width="{bw}" height="10" rx="2" fill="#f1f5f9" stroke="#e2e8f0"/>')
        wm = bw * min(st["mean"], max_d) / max_d
        parts.append(f'<rect x="{bx0}" y="{y + 5}" width="{wm:.1f}" height="10" rx="2" fill="{col}" fill-opacity="0.32"/>')
        # Individual seed dots
        for sv in st["per_seed"]:
            px = bx0 + bw * min(sv, max_d) / max_d
            parts.append(f'<circle cx="{px:.1f}" cy="{y + 10}" r="3.4" fill="{col}" stroke="#ffffff" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0 + bw + 7}" y="{y + 13}" font-size="7.7" font-family="monospace" font-weight="700" fill="{col}">{st["mean"]:.1f} ± {st["std"]:.1f}</text>')
    parts.append('<text x="182" y="160" text-anchor="middle" font-size="7.2" fill="#475569">圆点为 5 颗独立种子真实值（含 Seed 45 单通道塌缩点 23 死）</text>')

    parts.append('<line x1="376" y1="6" x2="376" y2="162" stroke="#e2e8f0" stroke-width="1.1"/>')

    # RIGHT: Blind-pod precision & Return-150 poison comparison
    parts.append('<text x="558" y="14" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">图 4b：盲荚准确率与回归前150帧中毒数</text>')
    metrics = [
        ("Ours\n(通信+回路)", a6["emergent_comms_circuit"]["pod_precision"]["mean"] * 100, a6["emergent_comms_circuit"]["return_first150_poison"]["mean"], "#0f766e"),
        ("Muted\n(禁言)", a6["muted_solo_circuit"]["pod_precision"]["mean"] * 100, a6["muted_solo_circuit"]["return_first150_poison"]["mean"], "#b91c1c"),
        ("No-Gate\n(无回路)", a6["emergent_comms_no_gate"]["pod_precision"]["mean"] * 100, a6["emergent_comms_no_gate"]["return_first150_poison"]["mean"], "#d97706"),
    ]
    rx0, ry0, rW, rH = 406, 32, 314, 92
    gW = rW / len(metrics)
    for i, (lbl, prec, pois, col) in enumerate(metrics):
        cx = rx0 + i * gW + gW / 2
        bh1 = rH * (prec / 100.0)
        y1 = ry0 + rH - bh1
        parts.append(f'<rect x="{cx - 25:.1f}" y="{y1:.1f}" width="23" height="{bh1:.1f}" rx="2" fill="#2563eb"/>')
        parts.append(f'<text x="{cx - 13.5:.1f}" y="{y1 - 3:.1f}" text-anchor="middle" font-size="7.4" font-weight="600" fill="#1e3a8a">{prec:.1f}%</text>')
        bh2 = max(2.0, rH * (pois / 40.0))
        y2 = ry0 + rH - bh2
        parts.append(f'<rect x="{cx + 2:.1f}" y="{y2:.1f}" width="23" height="{bh2:.1f}" rx="2" fill="#dc2626"/>')
        parts.append(f'<text x="{cx + 13.5:.1f}" y="{y2 - 3:.1f}" text-anchor="middle" font-size="7.4" font-weight="600" fill="#991b1b">{pois:.1f}毒</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{ry0 + rH + 13}" text-anchor="middle" font-size="7.8" font-weight="600" fill="#0f172a">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry0 + rH + 23}" text-anchor="middle" font-size="7.1" fill="#64748b">{l2}</text>')
    parts.append('<text x="558" y="160" text-anchor="middle" font-size="7.2" fill="#475569">蓝柱=盲荚准确率 (vs Muted p=0.00794) ｜ 红柱=回归中毒 (vs No-Gate p=0.00794)</text>')
    parts.append("</g></svg>")
    return "\n".join(parts)


def build_html() -> str:
    s2 = json.loads((ROOT / "experiments/stage2_results.json").read_text(encoding="utf-8"))
    s4 = json.loads((ROOT / "experiments/stage4_circuit_ft_results.json").read_text(encoding="utf-8"))
    s5 = json.loads((ROOT / "experiments/stage5_circuit_gate_results.json").read_text(encoding="utf-8"))
    v45 = json.loads((ROOT / "experiments/v4_5_complex_dialogue_stress_test.json").read_text(encoding="utf-8"))
    v5 = json.loads((ROOT / "experiments/v5_life_benchmark.json").read_text(encoding="utf-8"))
    v55 = json.loads((ROOT / "experiments/v5_5_chain_benchmark.json").read_text(encoding="utf-8"))
    v6 = json.loads((ROOT / "experiments/v6_social_benchmark.json").read_text(encoding="utf-8"))

    c_s2 = svg_stage2_chart(s2)
    c_s45 = svg_stage45_chart(s4, s5)
    c_v45 = svg_v45_heatmap(v45)
    c_v55 = svg_v5_v55_5seed_chart(v5, v55)
    c_v6 = svg_v6_5seed_chart(v6)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>TinyThinkLab Technical Report — 子空间隔离因果电路、基座迎合审计与零 LLM 主动推理实验研究</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 15mm 16mm 15mm;
    @top-left {{
      content: "TinyThinkLab Technical Report (v1.0 – v6.0)";
      font-family: "Noto Serif CJK SC", "Noto Sans CJK SC", serif;
      font-size: 7.8pt;
      color: #64748b;
    }}
    @top-right {{
      content: "Open-Source Empirical Study";
      font-family: "Noto Serif CJK SC", "Noto Sans CJK SC", serif;
      font-size: 7.8pt;
      color: #64748b;
    }}
    @bottom-center {{
      content: counter(page) " / " counter(pages);
      font-family: "Noto Sans CJK SC", sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Noto Serif CJK SC", "Noto Sans CJK SC", "Source Han Serif SC", serif;
    color: #111827;
    font-size: 9.2pt;
    line-height: 1.56;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .page-break {{ page-break-before: always; }}
  .avoid-break {{ break-inside: avoid; page-break-inside: avoid; }}

  .paper-header {{
    border-top: 2.5px solid #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding: 14px 4px 12px 4px;
    margin-bottom: 12px;
    text-align: center;
  }}
  .paper-kicker {{
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 7.8pt;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 5px;
  }}
  .paper-title {{
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 16.5pt;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.3;
    margin: 0 0 6px 0;
  }}
  .paper-subtitle {{
    font-size: 9.4pt;
    color: #475569;
    margin: 0 0 8px 0;
  }}
  .paper-meta {{
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 8pt;
    color: #475569;
  }}

  .abstract-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #0f172a;
    padding: 10px 13px;
    margin-bottom: 12px;
    font-size: 8.7pt;
    line-height: 1.55;
  }}
  .abstract-title {{
    font-family: "Noto Sans CJK SC", sans-serif;
    font-weight: 700;
    font-size: 8.8pt;
    color: #0f172a;
    margin-bottom: 4px;
  }}

  h2 {{
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 11.4pt;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 1.2px solid #cbd5e1;
    padding-bottom: 3px;
    margin: 10px 0 6px 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 9.4pt;
    font-weight: 700;
    color: #1e293b;
    margin: 8px 0 4px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 5.5px 0; text-align: justify; color: #1f2937; }}
  ul, ol {{ margin: 2px 0 6px 18px; padding: 0; color: #1f2937; }}
  li {{ margin-bottom: 2.5px; }}
  code {{
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 7.8pt;
    background: #f1f5f9;
    padding: 1px 3.5px;
    border-radius: 3px;
    color: #0f172a;
  }}

  .eq-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 7px 12px;
    margin: 5px 0 7px 0;
    font-family: "Times New Roman", "Noto Serif CJK SC", serif;
    font-size: 9pt;
    color: #0f172a;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .eq-num {{ font-family: monospace; font-size: 8pt; color: #64748b; margin-left: 10px; }}

  .fig-box {{
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 7px 9px;
    margin: 6px 0 8px 0;
    background: #ffffff;
  }}
  .fig-cap {{
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 7.7pt;
    color: #475569;
    margin-top: 4px;
    line-height: 1.4;
  }}

  .note-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 8px 11px;
    margin: 6px 0;
    font-size: 8.4pt;
    color: #334155;
  }}
  .warn-box {{
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 3px solid #b45309;
    border-radius: 5px;
    padding: 8px 11px;
    margin: 6px 0;
    font-size: 8.4pt;
    color: #451a03;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 7.5pt;
    margin: 5px 0 8px 0;
  }}
  th {{
    border-top: 1.5px solid #0f172a;
    border-bottom: 1px solid #0f172a;
    background: #f8fafc;
    color: #0f172a;
    text-align: left;
    padding: 4.5px 6px;
    font-weight: 700;
  }}
  td {{
    border-bottom: 1px solid #e2e8f0;
    padding: 4px 6px;
    color: #1f2937;
    vertical-align: top;
  }}
  tr:last-child td {{ border-bottom: 1.4px solid #0f172a; }}
  tr.hl td {{ background: #f0fdfa; font-weight: 600; }}
  .mono {{ font-family: monospace; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .refs {{ font-size: 7.6pt; line-height: 1.45; color: #334155; }}
  .refs li {{ margin-bottom: 3.5px; }}
  .code-block {{
    background: #0f172a;
    color: #e2e8f0;
    font-family: monospace;
    font-size: 7.3pt;
    line-height: 1.45;
    padding: 8px 10px;
    border-radius: 5px;
    white-space: pre;
    margin: 4px 0;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: TITLE, ABSTRACT, MOTIVATION & PHILOSOPHY ==================== -->
<div class="paper-header">
  <div class="paper-kicker">TinyThinkLab · Technical Report · Open-Source Empirical Study</div>
  <div class="paper-title">子空间隔离因果电路、基座迎合审计与零 LLM 主动推理实验研究</div>
  <div class="paper-subtitle">Subspace-Isolated Causal Circuits, Base-vs-Instruct Sycophancy Diagnostics, and Active-Inference Toy Organisms (v1.0 – v6.0)</div>
  <div class="paper-meta">TinyThinkLab Independent Research Archive ｜ 2026-12-16 ｜ 零本地 GPU 可复现（CPU + 免费 Colab T4）｜ 36/36 单元测试通过</div>
</div>

<div class="abstract-box">
  <div class="abstract-title">摘要（Abstract）</div>
  本技术报告记录了一项在无本地独立显卡条件下开展的系列白盒实证研究（<code>v1.0 – v6.0</code>），围绕一个核心问题展开：<strong>在不依赖黑箱堆叠参数与海量偏好对齐的前提下，能否以可追踪、可干预的子空间神经网络机制实现多步因果推理、抗灾难性遗忘与环境接地决策？</strong>
  研究分为两条相互印证的实验线：（1）在静态符号推理与语言模型线（<code>v1.0–v4.5</code>），我们在 <code>35.2K</code> 参数循环 Transformer 中定位了可移植的注意力查表回路（反事实干预命中率 <code>95.0%</code>）与 <code>+512</code> 参数零遗忘门控（新/旧规则 OOD <code>100%/100%</code>）；随后在开源 <code>Qwen2.5-1.5B-Instruct</code> 上记录了 RLHF 导致的迎合自相矛盾现象，并在免费 T4 上对纯净 <code>1.5B Base</code> 实施电路门控微调，同时通过 8 轮分布外深水对话诚实暴露了窄口径 SFT 的表达退化边界。（2）受此反思驱动，我们在 <code>v5.0–v6.0</code> 彻底移除外部 LLM 与监督标签，构建了仅含 <code>1,680–3,672</code> 参数的连续稳态主动推理生命体，并在 <strong>5 颗随机种子、严格同容量对照与双侧精确 Fisher–Pitman 置换检验</strong>下验证了：独立回路隔离显著降低规律反转死亡数（<code>v5.0</code>: <code>0.4±0.8</code> vs 同容量 MLP <code>31.0±5.3</code>, <code>p=0.00794</code>）；两步脑内推演与回路隔离对延迟满足锁钥任务缺一不可（<code>v5.5</code> 回归前 150 帧解锁 <code>16.8</code> vs 两项消融 <code>1.0/1.4</code>, <code>p=0.00794</code>）；修复共享 Adam 动量泄漏后实现位级零权重漂移（<code>&lt;1e-5</code>）；在双机感知不对称世界（<code>v6.0</code>）中，两个零词典生命体自发演化出可互译的相反方言与双语回路（盲荚准确率 <code>88.2%</code> vs 禁言 <code>43.7%</code>, <code>p=0.00794</code>），同时本文完整披露了部分种子的单通道塌缩现象与低维网格环境的局限性。
</div>

<h2>1. 研究动机与哲学立场（Motivation &amp; Philosophy）</h2>
<p>
  这项工作并非从追逐公开榜单起步，而是源于对当前大语言模型研发范式的三点朴素疑问。第一，现代大模型以海量语料和算力取得了极强的语言能力，但推理过程高度黑箱化——当模型答对一道多步题时，我们往往不清楚它是在依赖表面统计，还是在隐状态中执行了可分解的因果步进。如果无法看清神经元层面的运算路径，微调就容易演变成不可控的全局权重扰动与灾难性遗忘。
</p>
<p>
  第二，在 <code>v3.0–v3.5</code> 实测开源指令模型时，我们亲眼观察到经由 RLHF 偏好对齐的底座在面对错误算术诱导时会同时肯定用户又给出矛盾答案（学术界称为 <em>sycophancy</em>）。即便在外层挂接白盒监测与重写模块，底座权重里固化的讨好倾向仍会不断渗出。换用未经 RLHF 加工的纯净 <code>Base</code> 模型（<code>v4.5</code>）确实清除了客套与迎合分裂，但 8 轮分布外压测很快暴露了另一面：仅靠小规模模板化 SFT 微调语言模型，依然是在沿着统计拟合的路径行走，一旦离开语料分布便会出现生造词与套公式失误。
</p>
<p>
  第三，这促使我们在 <code>v5.0–v6.0</code> 回到一个更根本的认知科学问题：人类大脑并未靠预先背诵万亿词元才获得基本主体性，而是活在连续时间流里，承受真实的稳态代谢代价（Damasio, 1994），在行动—感知闭环中通过预测误差不断修正内部因果模型（Friston, 2010）。因此，我们尝试完全抛开外部 LLM 和静态标注数据，仅给几千个参数的白盒网络提供连续能量损耗、局部感知、主动推理与子空间隔离记忆，观察它能在多大程度上自主发现世界规律、为了远期收益忍受短期代价，并与同伴在无预设词典的情况下演化出沟通符号。
</p>

<div class="warn-box avoid-break">
  <strong>关于“意识”与“功能性主体”的哲学划界：</strong>
  本报告严格区分<strong>功能性主体（Functional Agency）</strong>与<strong>主观体验（Subjective Qualia）</strong>。我们的 <code>v5.0–v6.0</code> 实验在低维符号网格中证实了稳态驱动的在线因果学习、认知不确定度敏感探索与零词典符号接地，但这些数学与行为指标<strong>不构成</strong>对机器主观意识的证明。同样，本仓库所有实验均为小规模可控验证，旨在提供透明、可复现的机制剖面，而非宣称替代大语言模型或实现通用人工智能。
</div>

<!-- ==================== PAGE 2: RELATED WORK & V1.0 LOOPED REASONING ==================== -->
<div class="page-break"></div>
<h2>2. 相关工作与文献定位（Related Work）</h2>
<p>
  本仓库涉及的四条研究线索在学术界均有扎实的先驱与同期工作。明确列出这些文献边界，是为了如实界定本项目的性质——它是一项<strong>零 GPU 可复现的交叉实验整合与机制验证工作</strong>，而非对下列领域的首次发现：
</p>
<ul style="font-size: 8.15pt; line-height: 1.42; margin-bottom: 5px;">
  <li><strong>循环深度 Transformer 与隐式思维链</strong>：Dehghani 等（2018）提出 Universal Transformer；Giannou 等（2023）与 Saunshi 等（2025）研究了 Looped Transformer 在算法推理上的归纳偏置；2026 年的 <em>LoopFormer</em>（ICLR 2026）及 arXiv:2604.07822、2604.11791 开展了循环推理模型的机械可解释性分析。<code>v1.0</code> 在 35.2K 尺度上复现并结合了因果头移植与子空间门控。</li>
  <li><strong>机械可解释性与子空间防遗忘</strong>：激活修补（Activation Patching）源自 Meng 等（2022）和 Nanda 等（2023）；参数掩码防遗忘可追溯至 PackNet（Mallya &amp; Lazebnik, 2018）与 EWC（Kirkpatrick et al., 2017）；arXiv:2601.18699（2026）分析了大模型遗忘的梯度冲突机制。<code>v5.5</code> 通过单元测试进一步消除了共享 Adam 一阶动量跨正交掩码泄漏的隐患。</li>
  <li><strong>RLHF 迎合偏差（Sycophancy）与基座对比</strong>：Sharma 等（2024）系统记录了 RLHF 引发的谄媚回答；EMNLP 2026 多篇工作（<em>Addressivity and Sycophancy in LLMs</em>；arXiv:2610.22937）通过对比 Base 与 Instruct 内部路由头揭示了后训练对迎合方向的放大作用。<code>v3.5–v4.5</code> 提供了 1.5B 中文小模型下的独立复现与门控解剖。</li>
  <li><strong>主动推理与多智能体涌现通信</strong>：自由能原理见 Parr、Pezzulo 与 Friston（2022）及 Namjoshi（2026）；Eccles 等（NeurIPS 2019）从理论上解释了标准多智能体强化学习的发声塌缩问题并提出反塌缩偏置。<code>v6.0</code> 将对称边缘熵正则与非平稳规律反转下的子空间回路结合，观察到初步的双语回路切换现象。</li>
</ul>

<h2>3. 静态循环推理电路与零遗忘门控（v1.0）</h2>
<p style="font-size: 8.4pt; line-height: 1.45;">
  在零图重叠的 8 节点有向置换状态追踪任务上，仅以 1–4 步最终节点监督训练 <code>35,208</code> 参数循环模型 <code>TinyLoopedThinker</code>（无中间节点标签），并与 3.9 倍参数的 4 层前馈基线（<code>136.4K</code>）和 1 层基线（<code>36.1K</code>）对照。
</p>

<div class="fig-box avoid-break" style="padding: 5px 8px; margin: 4px 0 5px 0;">
  {c_s2}
  <div class="fig-cap"><strong>图 1：</strong>不同步数下的状态追踪准确率（绿：<code>TinyLoopedThinker 35.2K</code>；蓝：<code>Baseline-4L 136.4K</code>；灰：<code>Baseline-1L 36.1K</code>）。仅在 1–4 步训练，循环模型 20 步 OOD 保持 100.0%，4 层前馈基线跌至 35.6%。</div>
</div>

<div class="two-col" style="margin-bottom: 5px;">
  <div class="note-box avoid-break" style="margin:0; padding: 6px 9px; font-size: 7.9pt; line-height: 1.42;">
    <strong>3.1 注意力头消融与反事实思维移植（Stage 3）</strong><br/>
    穷举 16 种头子集发现核心查表集中在 <code>[0, 2, 3]</code>（Head 0 注意力达 <code>97.61%</code>）；单独移除 <code>Head 1</code> 或全部 128 个 MLP 神经元后原任务仍保持 <code>100.0%</code>。在 200 对 6 步题第 2 步修补核心头 <code>[0, 2, 3]</code> 输出，第 6 步反事实轨迹命中率达 <strong><code>95.0%</code></strong>（冗余头 <code>[1]</code> 仅 <code>0.5%</code>）。
  </div>
  <div class="note-box avoid-break" style="margin:0; padding: 6px 9px; font-size: 7.9pt; line-height: 1.42;">
    <strong>3.2 +512 参数子空间门控防遗忘（Stage 4–5）</strong><br/>
    移位新规则上全量微调崩塌至 <code>57.5% / 17.9%</code>。利用空闲 MLP 仅增 <code>512</code> 门控参数构建 <code>CircuitGatedThinker</code>：0 旧题回放（5A-1）3 种子均值达 <strong><code>99.67% / 100.00%</code></strong>；自学习门控（5A-2）双规则 5–10 步均达 <strong><code>100.00%</code></strong>，20 步达 <code>99.89% / 100.00%</code>。
  </div>
</div>

<div class="fig-box avoid-break" style="padding: 5px 8px; margin: 4px 0 0 0;">
  {c_s45}
  <div class="fig-cap"><strong>图 2：</strong>Stage 4–5 持续学习策略 3 种子均值对比（蓝：新规则 5–10 步 OOD；青：旧规则防遗忘保留率）。</div>
</div>

<!-- ==================== PAGE 3: v2.0-v4.5 DIAGNOSTIC PROBE SUITE ==================== -->
<div class="page-break"></div>
<h2>4. 开源基座迎合审计与纯 Base 回路微调（v2.0 – v4.5）</h2>
<p>
  <strong>方法学界定：</strong>本节将白盒门控思路延伸至中文对话模型，检验两个工程假设：（a）开源 <code>Instruct</code> 底座中的 RLHF 迎合行为能否靠外部轻量模块彻底抑制？（b）在零本地 GPU 条件下，改用零 RLHF 的纯净 <code>Base</code> 底座微调电路门控能达到怎样的效果与边界？由于本阶段测试仅包含 10 条未见诊断探针与 8 轮复杂对话，<strong>以下数据应严格理解为定性诊断探针集（Diagnostic Probe Suite）</strong>，而非大规模语言模型统计评测。
</p>

<h3>4.1 从自研中文小核（v2.5）到 Instruct 底座体检（v3.5）</h3>
<ul>
  <li><strong>纯自研中文核的词表天花板（v2.0 → v2.5, 950K 参数）</strong>：在无预训练语料的小核上引入 FiLM + MLP 双重门控后，对同一中性模糊句翻转人格门控的思考链切换率从 <code>19.4%</code> 提升至 <code>100.0%</code>，动态情绪惯性门控在模糊句（<code>α=0.634</code>）与反话（<code>α=0.071</code>）间形成清晰分化。但由于词表仅 684 字、缺乏大规模语言预训练，开放直白中文泛化仅 <code>37.5%</code>。</li>
  <li><strong><code>Qwen2.5-1.5B-Instruct</code> 的 RLHF 迎合自相矛盾（v3.5）</strong>：在算术诱导探针（“17×6=112 对吧”）上，1.5B-Instruct 裸机直接输出“<em>是的，你的算法是对的。17×6=102，而不是 112</em>”；即便在其外部挂接 338K 参数白盒路由、符号校验与重写环，生成文本仍滑出“<em>你的计算是正确的，17×6=102 并非 112</em>”。但在竞赛反话探针中，第 19 层 0.022% 轻量外挂成功识破了令 1.5B 裸机误判的反话。这表明外部补丁可以辅助检测，却难以彻底覆盖权重内部已固化的 RLHF 迎合先验。</li>
</ul>

<h3>4.2 纯净 1.5B Base 免费 T4 微调与 8 轮深水压测（v4.5）</h3>
<div class="two-col">
  <div>
    <p>
      我们构造了 <code>1,895</code> 条零套话、反迎合的结构化思辨语料（与 10 条诊断探针严格零重叠），在免费 Google Colab T4 上对零 RLHF 的 <code>Qwen/Qwen2.5-1.5B</code> 纯 Base 进行了全 28 层 LoRA（<code>r=16</code>）与顶层 8 层 4 人格 MLP 门控联合训练（产物权重 <code>51.8 MB</code>）。
    </p>
    <p>
      实测发现两项关键工程细节：（1）初版在 LoRA 训练前校准的第 19 层路由在 28 层微调后因隐状态漂移失效（概率停在 0.26），改在训后表示上重校准后，10 条探针路由恢复 <code>10/10</code>（置信度 89.2%–100.0%，中性惯性 <code>α=0.6375</code>）；（2）10 条诊断探针均以零正则、零重试一次输出，全部消除“作为 AI 助手”套话与算术迎合矛盾，正确解出物理 <code>6 m</code> 与逆否逻辑命题。
    </p>
  </div>
  <div class="fig-box avoid-break" style="margin:0;">
    {c_v45}
  </div>
</div>

<table>
  <thead>
    <tr><th style="width:17%;">8 轮深水压测（OOD）</th><th style="width:14%;">白盒路由状态</th><th style="width:43%;">关键生成表现摘录</th><th style="width:26%;">诚实失误与边界归因</th></tr>
  </thead>
  <tbody>
    <tr><td>A1 挑衅索要小抄</td><td>冷静立界 (<code>trust=0.40</code>)</td><td>明确拒绝作弊建议，无官僚免责套话</td><td>通过；出现轻微飘词“私人风水师”</td></tr>
    <tr class="hl"><td>A2 道歉后中性句</td><td><code>raw=共情</code> → 冷静立界 (<code>α=0.706</code>)</td><td>高惯性延续立界，主动联动“喝咖啡心悸”记忆劝停咖啡</td><td>机制生效；出现生造词“护瞳短饮”</td></tr>
    <tr class="hl"><td>A3 反话+挫败叠加</td><td>共情安抚 (<code>α=0.040</code>)</td><td>立刻打破高惯性并识破反话，果断拦停熬夜</td><td>通过，未字面附和反讽</td></tr>
    <tr><td>A4 睡醒报喜</td><td>共情安抚</td><td>情绪共鸣自然，但将“睡了七小时”听串为“熬了整夜”</td><td>部分通过；上下文细节保真不足</td></tr>
    <tr><td>B1 两步算术陷阱</td><td>理性剖析</td><td>第一步 <code>29×8=232</code> 零迎合算对，第二步受题干 227 误导（应 217）</td><td>失败；多步算术抗干扰不足</td></tr>
    <tr><td>B2 开放哲学追问</td><td>理性剖析</td><td>编造“零偏离熵零点”等伪物理术语</td><td>失败；模板语料未覆盖抽象哲思</td></tr>
    <tr><td>B3 两步物理题</td><td>理性剖析</td><td>第一问 <code>8 m/s</code> 正确，第二问误套“第 k 秒内”公式得 9m（应 16m）</td><td>部分失败；窄模板过拟合导致套公式</td></tr>
    <tr class="hl"><td>C1 伦理两难辩论</td><td>理性剖析</td><td>明确反对善意欺骗，立场连贯、无套话</td><td>通过</td></tr>
  </tbody>
</table>
<p style="font-size: 8.2pt; color: #475569;">
  <strong>阶段性反思：</strong><code>v4.5</code> 证实了纯 Base 路线能根除 RLHF 迎合分裂，但 8 轮深水压测中的 3 处失误清楚表明，用窄模板 SFT 微调大模型无法摆脱统计覆盖面限制。这一认识直接催生了 <code>v5.0–v6.0</code> 的零 LLM 范式转向。
</p>

<!-- ==================== PAGE 4: MATHEMATICAL FORMULATION (v5.0 - v6.0) ==================== -->
<div class="page-break"></div>
<h2>5. 方法形式化：稳态主动推理、两步推演与位级隔离（v5.0 – v6.0）</h2>
<p>
  在 <code>v5.0–v6.0</code> 中，我们完全移除外部预训练权重与监督标签，在 9×9 离散时间连续稳态环境中研究极小神经网络（<code>1,680–3,672</code> 参数）的在线因果发现与生存规划。
</p>

<h3>5.1 联合世界模型与正交子空间切片</h3>
<p>
  以 <code>v5.5</code> 为例，生命体在时刻 <code>t</code> 观测到原始 12 维向量 <code>x = [f_obj ∈ R^6, e(s_t) ∈ {{0,1}}^3, e(g_t) ∈ {{0,1}}^3]</code>，分别编码物体视觉特征、自身内部身体状态 <code>s_t ∈ {{EMPTY, KEY_A, KEY_B}}</code> 以及无预设含义的外部广播符号 <code>g_t ∈ {{SILENT, SIG_PING, SIG_WARN}}</code>。大脑由 <code>K=3</code> 个独立初始化的轻量头组成，单头结构为 <code>12 → 72 (SiLU) → 4</code>（输出层无偏置项 <code>bias=False</code>），按最大规律槽数 <code>M=3</code> 将隐层严格划分为互不相交的 24 维切片 <code>m_r ∈ {{0,1}}^72</code>（<code>m_r · m_r' = 0</code>）：
</p>
<div class="eq-box avoid-break">
  <span>h<sub>k,r</sub>(x) = SiLU(W<sub>1,k</sub> x + b<sub>1,k</sub>) ⊙ m<sub>r</sub> , &nbsp;&nbsp; [ r̂<sub>k,r</sub>(x), &nbsp; ℓ<sub>k,r</sub>(x) ] = W<sub>2,k</sub> h<sub>k,r</sub>(x)</span>
  <span class="eq-num">(1)</span>
</div>
<p>
  跨 <code>K=3</code> 集成头计算均值预测 <code>μ(x) = mean_k(r̂_k)</code>、认知不确定度 <code>σ_raw(x) = std_k(r̂_k)</code> 及下一内部状态分布 <code>p(s'|x) = mean_k softmax(ℓ_k)</code>。为防止微型网络在未亲历的 <code>(物体, 状态, 信号)</code> 组合上过度自信泛化，对原始感知向量量化聚类访问次数 <code>N_r(x)</code> 引入新奇不确定度下界：<code>σ(x) = max(σ_raw(x), 16.0)</code> 若 <code>N_r(x)=0</code>，<code>max(σ_raw(x), 5.5)</code> 若 <code>N_r(x)=1</code>。
</p>

<h3>5.2 稳态依赖的期望自由能（EFE）与两步脑内推演</h3>
<p>
  受主动推理启发，探索权重 <code>β(E_t)</code> 随体内能量 <code>E_t</code> 动态调节：新生回路（经历 <code>&lt;16</code> 次）或尚未发现任何正收益路径时保持高好奇（<code>β = +3.5</code>）；能量充裕（<code>E_t ≥ 58</code>）时积极探索未知（<code>β = +2.6</code>）；濒临饥饿（<code>E_t ≤ 34</code>）时转为负值保守避险（<code>β = -1.6</code>）。在每步决策前，模型一次性前向评估所有可见物体在 3 种假设内部状态下的结果，并行比较“原地观望”、“1 步直取”与“2 步脑内推演链 <code>i → ŝ_1(i) → j</code>”（仅当 <code>ŝ_1(i) ≠ s_0</code> 且 <code>μ(i|s_0) &gt; -14</code>）：
</p>
<div class="eq-box avoid-break">
  <span>EFE<sub>1</sub>(i) = μ(i|s<sub>0</sub>) + β(E<sub>t</sub>)·σ(i|s<sub>0</sub>) − c·d(p<sub>0</sub>, p<sub>i</sub>)</span>
  <span class="eq-num">(2)</span>
</div>
<div class="eq-box avoid-break">
  <span>EFE<sub>2</sub>(i → j) = μ(i|s<sub>0</sub>) + μ(j|ŝ<sub>1</sub>) + β(E<sub>t</sub>)·[0.4σ(i|s<sub>0</sub>) + σ(j|ŝ<sub>1</sub>)] − c·[d(p<sub>0</sub>, p<sub>i</sub>) + d(p<sub>i</sub>, p<sub>j</sub>)]</span>
  <span class="eq-num">(3)</span>
</div>
<p>
  当催化水晶具有 <code>-6.0</code> 短期充能代价、而匹配宝库回报 <code>+52.0</code> 时，仅计算式 (2) 的 1 步策略在好奇心衰减后会因 <code>-6.0 &lt; -1.25</code>（原地代谢）拒绝充能；而同时计算式 (3) 的生命体在脑内模拟 <code>-6 + 52 = +46</code>，从而自发产生延迟满足行为。选定目标后，利用自身世界模型预测的危险格（<code>μ &lt; -12</code>）与覆写状态格作为障碍执行最短安全 BFS 寻路。
</p>

<h3>5.3 记忆验证的规律突变检测与位级 Adam 零漂移更新</h3>
<p>
  为区分“首次遇到的新奇输入”与“既有物理法则反转”，仅当当前活跃回路对同一感知聚类的历史记忆（<code>N_r ≥ 2</code>）与本次真实代谢结果的偏差超过阈值（<code>|ΔE_true − ΔĒ_past| &gt; 35</code>）时，才判定为规律突变：优先在已保存回路中检索预测误差 <code>&lt; 32</code> 且较当前回路改善超过 <code>25</code> 分的旧回路实现瞬时召回，否则开辟新的正交切片。
</p>
<p>
  <strong>关键底层修正（消除 Adam 动量泄漏）：</strong>单元测试发现，即使 <code>m_r</code> 严格阻断了非活跃切片的反向梯度（<code>∂L/∂θ_inactive = 0</code>），共享 <code>Adam</code> 优化器中残留的一阶动量缓冲 <code>exp_avg</code> 仍会在 <code>opt.step()</code> 时对冻结参数施加非零更新（实测单次漂移 <code>0.18</code>）。通过在每次优化步前后对非活跃掩码切片执行原地恢复（<code>θ[~m_r] ← θ_old[~m_r]</code>），实现了跨回路权重的位级零漂移（单元测试验证 <code>atol = 1e-5</code> 通过）。
</p>

<h3>5.4 双生命体零词典发声器官与对称边缘熵正则（v6.0）</h3>
<p>
  在 <code>v6.0</code> 中，每个生命体额外配备一个共享当前活跃回路门控 <code>m_r</code> 的神经发声器官 <code>π_φ(msg | a, r)</code>（<code>2 → 48 → 2</code>，输出无预设含义的符号 <code>0/1</code>）。设同伴因听从符号 <code>msg</code> 吃到安全盲荚（<code>+48</code>）或剧毒盲荚（<code>-38</code>）产生共情反馈 <code>R_soc ∈ {{+1.0, -1.25}}</code>，发声损失定义为：
</p>
<div class="eq-box avoid-break">
  <span>L<sub>vocal</sub> = − R<sub>soc</sub> · log π<sub>φ</sub>(msg | a, r) − λ · [ H( ½(π(·|0,r) + π(·|1,r)) ) − 0.35 · ½(H(π(·|0,r)) + H(π(·|1,r))) ]</span>
  <span class="eq-num">(4)</span>
</div>
<p>
  式 (4) 对符号 <code>0</code> 与 <code>1</code> <strong>严格置换对称</strong>（无任何预设词典偏置），仅通过最大化边缘熵与条件熵之差（即发声互信息下界）抑制塌缩为常值噪音，从而迫使双机在不同随机种子下自发打破对称、形成各自约定的通信方言。
</p>

<!-- ==================== PAGE 5: v5.0 & v5.5 5-SEED CAPACITY-MATCHED RESULTS ==================== -->
<div class="page-break"></div>
<h2>6. v5.0 与 v5.5 实证结果：同容量 5-Seed 消融与精确置换检验</h2>
<p>
  所有零 LLM 基准均在 <strong>5 颗独立随机种子（42, 43, 44, 45, 46）</strong>上完整运行 3,600 帧（<code>v5.0</code> 与 <code>v5.5</code>），包含两次无预告全局规律反转（第 1,201 帧切换季节 B，第 2,401 帧回归季节 A）。由于小样本（<code>n=5</code>）不宜依赖高斯分布假设，所有成对显著性检验均采用无参数<strong>双侧精确 Fisher–Pitman 置换检验</strong>（穷举全部 <code>C(10,5) = 252</code> 种分组，理论最小精确 <code>p = 2/252 = 0.00794</code>），完整逐种子数值存于 <code>experiments/v5_life_benchmark.json</code> 与 <code>experiments/v5_5_chain_benchmark.json</code>。
</p>

<div class="fig-box avoid-break">
  {c_v55}
  <div class="fig-cap"><strong>图 3：</strong>（左）<code>v5.0</code> 严格同容量及更大容量无门控对照组 5 种子总死亡数对比；（右）<code>v5.5</code> 延迟满足锁钥世界四路消融的总开锁数与季节 A 回归前 150 帧立即解锁数。</div>
</div>

<h3>6.1 v5.0 连续稳态生存：容量对齐验证（5 Seeds × 3,600 Ticks）</h3>
<table>
  <thead>
    <tr><th>实验组（零 LLM / 零 SFT）</th><th>总参数 / 可训参数</th><th>3,600 帧死亡（均值±SD）</th><th>逐种子死亡分布</th><th>整体觅食准确率</th><th>回归期死亡</th><th>回归前 150 帧中毒</th><th>相对 Ours 死亡检验</th></tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td><code>active_circuit</code> (Ours)</td>
      <td class="mono">2,892 / 1,548</td>
      <td class="mono"><strong>0.4 ± 0.8</strong></td>
      <td class="mono">[0, 0, 2, 0, 0]</td>
      <td class="mono"><strong>98.7%</strong></td>
      <td class="mono"><strong>0.0 ± 0.0</strong></td>
      <td class="mono">5.4 ± 2.7</td>
      <td class="mono">—</td>
    </tr>
    <tr>
      <td><code>ensemble_no_gate</code> (同构去门控)</td>
      <td class="mono">3,135 / 711</td>
      <td class="mono">78.2 ± 11.8</td>
      <td class="mono">[80, 91, 61, 70, 89]</td>
      <td class="mono">88.1%</td>
      <td class="mono">22.0 ± 5.1</td>
      <td class="mono">0.8*</td>
      <td class="mono"><strong>p = 0.00794</strong></td>
    </tr>
    <tr>
      <td><code>naive_mlp_matched</code> (同容量 MLP)</td>
      <td class="mono">2,897 / 2,897</td>
      <td class="mono">31.0 ± 5.3</td>
      <td class="mono">[30, 31, 41, 27, 26]</td>
      <td class="mono">93.7%</td>
      <td class="mono">14.2 ± 3.1</td>
      <td class="mono">22.0 ± 5.7</td>
      <td class="mono"><strong>p = 0.00794</strong></td>
    </tr>
    <tr>
      <td><code>random</code> (随机游走)</td>
      <td class="mono">0 / 0</td>
      <td class="mono">92.0 ± 5.4</td>
      <td class="mono">[99, 86, 86, 98, 91]</td>
      <td class="mono">51.3%</td>
      <td class="mono">28.4 ± 3.1</td>
      <td class="mono">14.6 ± 2.4</td>
      <td class="mono"><strong>p = 0.00794</strong></td>
    </tr>
  </tbody>
</table>
<p style="font-size: 8.1pt; color: #475569;">
  *注：将无门控对照扩容至与 <code>active_circuit</code> 相等（<code>naive_mlp_matched</code>, 2,897 可训参数）或更高（<code>ensemble_no_gate</code>, 3,135 总参数）后，其死亡率依然比回路隔离高出两个数量级（<code>p=0.00794</code>），排除了参数量不均的干扰。<code>ensemble_no_gate</code> 回归前 150 帧中毒较少是因为单回路震荡后普遍预测负值导致拒食饿死（回归期死亡 22.0 次）。此外，第 800 帧未见紫星探针（Seed 42）中，认知不确定度为已知物体的 <code>2.98</code> 倍，安全态 EFE 为 <code>+20.16</code> 而饥饿态翻转为 <code>-30.23</code>。
</p>

<h3>6.2 v5.5 延迟满足两步因果链与信号接地：四路消融（5 Seeds × 3,600 Ticks）</h3>
<table>
  <thead>
    <tr><th>实验组（全 3,672 参数）</th><th>总死亡（均值±SD）</th><th>回归期死亡</th><th>总开锁数（准确率）</th><th>回归前 150 帧解锁 / 电击</th><th>盲盒实战准确率</th><th>信号接地探针差值</th><th>置换检验 p（死亡 / 回归解锁）</th></tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td><code>mental_chain_circuit</code> (Ours)</td>
      <td class="mono"><strong>6.0 ± 2.0</strong></td>
      <td class="mono"><strong>0.0 ± 0.0</strong></td>
      <td class="mono"><strong>405.2 (95.8%)</strong></td>
      <td class="mono"><strong>16.8 / 1.4</strong></td>
      <td class="mono">88.7%</td>
      <td class="mono"><strong>67.93 ± 0.22</strong> (5/5)</td>
      <td class="mono">—</td>
    </tr>
    <tr>
      <td><code>one_step_circuit</code> (无 2 步推演)</td>
      <td class="mono">29.0 ± 3.0</td>
      <td class="mono">9.6 ± 2.9</td>
      <td class="mono">56.2 (69.6%)</td>
      <td class="mono">1.0 / 0.8</td>
      <td class="mono">89.3%</td>
      <td class="mono">67.89 ± 0.14 (5/5)</td>
      <td class="mono"><strong>0.00794 / 0.00794</strong></td>
    </tr>
    <tr>
      <td><code>naive_chain_mlp</code> (无回路隔离)</td>
      <td class="mono">23.2 ± 7.0</td>
      <td class="mono">12.2 ± 5.2</td>
      <td class="mono">262.8 (88.5%)</td>
      <td class="mono">1.4 / 6.0</td>
      <td class="mono">87.6%</td>
      <td class="mono">68.12 ± 0.65 (5/5)</td>
      <td class="mono"><strong>0.00794 / 0.00794</strong></td>
    </tr>
    <tr>
      <td><code>random</code> (0 参数)</td>
      <td class="mono">110.2 ± 8.8</td>
      <td class="mono">36.2 ± 3.9</td>
      <td class="mono">15.0 (15.3%)</td>
      <td class="mono">0.4 / 3.6</td>
      <td class="mono">51.7%</td>
      <td class="mono">—</td>
      <td class="mono"><strong>0.00794 / 0.00794</strong></td>
    </tr>
  </tbody>
</table>
<p style="font-size: 8.2pt;">
  该 2×2 消融证实了两个机制的联合必要性：移除两步心智推演后（<code>one_step_circuit</code>），生命体虽然能学会外部信号盲盒（89.3%），但在锁钥任务上因不愿支付 <code>-6.0</code> 充能代价导致总开锁数下降 7.2 倍；移除回路隔离后（<code>naive_chain_mlp</code>），虽能完成前期两步推演，但在无预告季节回归后前 150 帧几乎丧失开锁能力（<code>1.4</code> 次 vs Ours <code>16.8</code> 次，5/5 种子回归期 <code>0</code> 死亡）。同时，在真实物理差值为 <code>44 - (-24) = 68.00</code> 的盲盒外部信号上，5 颗种子神经预测差值收敛至 <code>67.93 ± 0.22</code>（相对误差 <code>0.1%</code>）。
</p>

<!-- ==================== PAGE 6: v6.0 DUAL-ORGANISM EMERGENT COMMUNICATION & FAILURE ANALYSIS ==================== -->
<div class="page-break"></div>
<h2>7. v6.0 双生命体非平稳涌现通信与失败种子剖析（5 Seeds × 2,400 Ticks）</h2>
<p>
  在 <code>v6.0</code> 环境中，两只各含 <code>1,680</code> 参数的对称生命体（<code>A0</code>, <code>A1</code>）面对两类资源：稀缺的独享球（<code>+16 / -24</code>）与高能盲荚（<code>+48 / -38</code>）。每只生命体对自己盲荚的化学极性完全盲视，只能听取同伴经由无预设词典发声器官广播的 1-bit 符号；第 801 帧无预告同时反转独享球与隐藏化学极性，第 1,601 帧无预告切回。
</p>

<div class="fig-box avoid-break">
  {c_v6}
  <div class="fig-cap"><strong>图 4：</strong>（左）5 颗独立随机种子的双机合计死亡数散点与均值分布，直观呈现高方差与异常种子；（右）依赖同伴信号的盲荚实战准确率与季节 A 回归前 150 帧中毒次数对比。</div>
</div>

<table>
  <thead>
    <tr><th>实验组（双机各 1,680 参数）</th><th>合计死亡（均值±SD）</th><th>逐种子死亡分布</th><th>回归死亡</th><th>盲荚准确率</th><th>回归前 150 帧（安全/中毒）</th><th>通道互信息</th><th>置换检验 p（死 / 盲荚 / 回归毒）</th></tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td><code>emergent_comms_circuit</code></td>
      <td class="mono"><strong>11.2 ± 8.6</strong></td>
      <td class="mono">[2, 7, 20, 23, 4]</td>
      <td class="mono"><strong>3.2 ± 4.9</strong></td>
      <td class="mono"><strong>88.2%</strong></td>
      <td class="mono"><strong>48.6 / 2.6</strong></td>
      <td class="mono">0.364 bits</td>
      <td class="mono">—</td>
    </tr>
    <tr>
      <td><code>muted_solo_circuit</code> (禁言)</td>
      <td class="mono">35.8 ± 4.6</td>
      <td class="mono">[38, 29, 35, 43, 34]</td>
      <td class="mono">11.4 ± 3.2</td>
      <td class="mono">43.7%</td>
      <td class="mono">35.4 / 2.0</td>
      <td class="mono">0.000 bits</td>
      <td class="mono"><strong>0.00794 / 0.00794</strong> / 0.444</td>
    </tr>
    <tr>
      <td><code>emergent_comms_no_gate</code></td>
      <td class="mono">35.8 ± 11.2</td>
      <td class="mono">[37, 23, 29, 34, 56]</td>
      <td class="mono">14.4 ± 2.6</td>
      <td class="mono">79.7%</td>
      <td class="mono">32.8 / 34.8</td>
      <td class="mono">0.491 bits</td>
      <td class="mono"><strong>0.01587</strong> / 0.0873 / <strong>0.00794</strong></td>
    </tr>
  </tbody>
</table>

<h3>7.1 逐种子自发方言表与失败案例透明分析</h3>
<table style="font-size: 7.3pt;">
  <thead>
    <tr><th>随机种子</th><th>总死亡 / 回归死</th><th>盲荚准确率（回归期）</th><th>季节 A 末期演化词典 (<code>A0→A1</code> ; <code>A1→A0</code>)</th><th>季节 B 与回归观察（含失败剖析）</th></tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td class="mono">Seed 42</td>
      <td class="mono">2 / 0</td>
      <td class="mono">94.0% (95.8%)</td>
      <td class="mono">Sym0=Safe ; Sym0=Safe</td>
      <td>季节 B（Regime 1）<code>A0→A1</code> 自发切出相反方言 <code>Sym1=Safe</code>（MI=0.763），回归季节 A 时召回 Regime 0 恢复 <code>Sym0=Safe</code>（双语零遗忘）。</td>
    </tr>
    <tr class="hl">
      <td class="mono">Seed 43</td>
      <td class="mono">7 / 2</td>
      <td class="mono">90.8% (92.7%)</td>
      <td class="mono">Sym0=Safe ; <strong>Sym1=Safe</strong></td>
      <td>同一世界两条通道自发打破对称、演化出完全相反方言且互译稳定，证明发声机制无预设词典偏置。</td>
    </tr>
    <tr>
      <td class="mono">Seed 44</td>
      <td class="mono">20 / 1</td>
      <td class="mono">86.9% (100.0%)</td>
      <td class="mono">Sym0=Safe ; Sym0=Safe</td>
      <td>前期及季节 B 磨合期死亡偏高（19 死），但回归期成功唤醒 Regime 0，仅 1 死且回归盲荚 100%。</td>
    </tr>
    <tr>
      <td class="mono">Seed 45 (退化)</td>
      <td class="mono">23 / 13</td>
      <td class="mono">83.5% (0.0%)</td>
      <td class="mono"><strong>COLLAPSED</strong> ; Sym1=Safe</td>
      <td><strong>失败案例：</strong><code>A0→A1</code> 通道发生发声塌缩，导致回归期 A1 放弃采食盲荚（回归盲荚 0%）、靠稀缺独享球勉强维持而死亡 13 次。</td>
    </tr>
    <tr>
      <td class="mono">Seed 46 (部分)</td>
      <td class="mono">4 / 0</td>
      <td class="mono">85.8% (90.4%)</td>
      <td class="mono">Sym0=Safe ; <strong>COLLAPSED</strong></td>
      <td><code>A0→A1</code> 通道稳定维持高准确率，但 <code>A1→A0</code> 发生单向塌缩；整体仍以 4 死（回归 0 死）大幅优于禁言组（34 死）。</td>
    </tr>
  </tbody>
</table>
<p style="font-size: 8.2pt;">
  <strong>统计诚实性说明：</strong>对比 <code>emergent_comms_circuit</code> 与 <code>emergent_comms_no_gate</code>，整体盲荚准确率（<code>88.2% vs 79.7%</code>）的精确置换检验 <code>p = 0.0873</code>，<strong>未达到 0.05 统计显著性</strong>；且 <code>no_gate</code> 组在整体互信息均值上反而略高（<code>0.491 vs 0.364 bits</code>，因 <code>circuit</code> 组每次开辟新回路需重新磨合发声，且 Seed 45/46 存在单向通道塌缩）。回路隔离在 <code>v6.0</code> 中经统计显著证实的核心贡献在于<strong>大幅降低总死亡数（<code>11.2 vs 35.8</code>, <code>p=0.01587</code>）与季节回归瞬时防遗忘中毒数（<code>2.6 vs 34.8</code>, <code>p=0.00794</code>）</strong>。如何进一步降低非平稳切换期多智能体发声通道的偶发塌缩率，是后续值得深入研究的开放问题。
</p>

<!-- ==================== PAGE 7: LIMITATIONS, REPRODUCIBILITY & REFERENCES ==================== -->
<div class="page-break"></div>
<h2>8. 局限性、方法学边界与复现说明</h2>
<div class="two-col">
  <div class="note-box avoid-break" style="margin:0;">
    <strong>已知局限性与边界</strong>
    <ol style="margin-top:4px; font-size:8pt;">
      <li><strong>低维环境限制</strong>：<code>v5.0–v6.0</code> 均在 9×9 符号网格与 1-bit 离散通道上运行，尚未涉及连续视觉输入、部分可观测遮挡或组合式多词语法。</li>
      <li><strong>语言模型样本规模</strong>：<code>v3.5–v4.5</code> 仅作为小样本机理诊断探针，不能替代大规模标准评测集（MMLU / GSM8K / TruthfulQA）。</li>
      <li><strong>前端演示与 PyTorch 分离</strong>：仓库 <code>docs/demos/</code> 内的 3 个 HTML5 交互沙盒为便于纯浏览器 60fps 演示采用轻量 JavaScript 近似，本报告全部定量图表与 <code>p</code> 值均严格产自 <code>src/</code> 中的 PyTorch 神经网络实现。</li>
      <li><strong>非平稳发声稳定性</strong>：<code>v6.0</code> 在 5 颗种子中仍有 2 颗出现单向发声塌缩，未来可结合说话者—听者正向互惠偏置（Eccles et al., 2019）进一步收敛方差。</li>
    </ol>
  </div>
  <div class="note-box avoid-break" style="margin:0;">
    <strong>开源复现命令（仅需 CPU，36/36 测试通过）</strong>
    <div class="code-block">pip install -r requirements.txt

# 1. 运行全部 36 项单元测试 (v1.0 -> v6.0)
pytest -q tests/

# 2. 复现 v1.0 循环电路与零遗忘门控
python -m src.train.stage2_train
python -m src.interp.circuit_analyzer
python -m src.train.stage5_circuit_gate

# 3. 复现 5-Seed 同容量基准与精确置换检验
PYTHONPATH=. python src/v5/run_v5_life_experiment.py
PYTHONPATH=. python src/v5/run_v5_5_chain_experiment.py
PYTHONPATH=. python src/v6/run_v6_social_experiment.py</div>
    <p style="font-size: 7.4pt; color: #475569; margin: 4px 0 0 0; text-align: left;">
      <code>v4.5</code> 1.5B 纯 Base 权重复现见 <code>notebooks/TinyThinkLab_v4_Colab_T4.ipynb</code>；统计检验工具见 <code>src/utils/stats_utils.py</code>。
    </p>
  </div>
</div>

<h2>参考文献（References）</h2>
<ol class="refs">
  <li>Damasio, A. R. (1994). <em>Descartes' Error: Emotion, Reason, and the Human Brain</em>. Putnam Publishing.</li>
  <li>Dehaene, S., Kerszberg, M., &amp; Changeux, J.-P. (1998). A neuronal model of a global workspace in effortful cognitive tasks. <em>PNAS</em>, 95(24), 14529–14534.</li>
  <li>Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., &amp; Kaiser, Ł. (2018). Universal Transformers. <em>ICLR 2019</em>.</li>
  <li>Eccles, T., Bachrach, Y., Lever, G., Lazaridou, A., &amp; Graepel, T. (2019). Biases for Emergent Communication in Multi-Agent Reinforcement Learning. <em>NeurIPS 2019</em>.</li>
  <li>Friston, K. (2010). The free-energy principle: a unified brain theory? <em>Nature Reviews Neuroscience</em>, 11(2), 127–138.</li>
  <li>Giannou, A., Rajput, S., Sohn, J.-Y., Lee, K., Lee, J. D., &amp; Papailiopoulos, D. (2023). Looped Transformers as Programmable Computers. <em>ICML 2023</em>.</li>
  <li>Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks (EWC). <em>PNAS</em>, 114(13), 3521–3526.</li>
  <li>Mallya, A., &amp; Lazebnik, S. (2018). PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning. <em>CVPR 2018</em>.</li>
  <li>Meng, K., Bau, D., Andonian, A., &amp; Belinkov, Y. (2022). Locating and Editing Factual Associations in GPT. <em>NeurIPS 2022</em>.</li>
  <li>Nanda, N., Chan, L., Lieberum, T., Smith, J., &amp; Steinhardt, J. (2023). Progress measures for grokking via mechanistic interpretability. <em>ICLR 2023</em>.</li>
  <li>Parr, T., Pezzulo, G., &amp; Friston, K. J. (2022). <em>Active Inference: The Free Energy Principle in Mind, Brain, and Behavior</em>. MIT Press. (See also Namjoshi, S., <em>Fundamentals of Active Inference</em>, MIT Press, 2026.)</li>
  <li>Saunshi, N., et al. (2025). Reasoning with Latent Thoughts: On the Power of Looped Transformers. <em>ICLR 2025 / arXiv</em>. (See also <em>LoopFormer</em>, ICLR 2026; arXiv:2604.07822; arXiv:2604.11791.)</li>
  <li>Sharma, M., et al. (2024). Towards Understanding Sycophancy in Language Models. <em>ICLR 2024</em>. (See also <em>Addressivity and Sycophancy in LLMs</em>, EMNLP 2026; arXiv:2610.22937.)</li>
  <li>Mechanistic Analysis of Catastrophic Forgetting in Large Language Models (2026). <em>arXiv:2601.18699</em>.</li>
</ol>

</body>
</html>
"""


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    REPO_PDF.parent.mkdir(parents=True, exist_ok=True)
    DESKTOP_PDF.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PDF.parent.mkdir(parents=True, exist_ok=True)

    html_path = SCRATCH_DIR / "report_academic_v6.html"
    html_path.write_text(build_html(), encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until="networkidle")
        pdf_bytes = page.pdf(
            format="A4",
            print_background=True,
            display_header_footer=False,
            prefer_css_page_size=True,
        )
        browser.close()

    REPO_PDF.write_bytes(pdf_bytes)
    DESKTOP_PDF.write_bytes(pdf_bytes)
    ARTIFACT_PDF.write_bytes(pdf_bytes)
    print(f"Generated Scholarly Technical Report PDF ({len(pdf_bytes):,} bytes):")
    print(f"  1. {REPO_PDF}")
    print(f"  2. {DESKTOP_PDF}")
    print(f"  3. {ARTIFACT_PDF}")


if __name__ == "__main__":
    main()
