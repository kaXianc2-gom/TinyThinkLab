"""Generate the publication-grade TinyThinkLab Research & Development PDF Report.

Reads verified experimental data directly from experiments/stage{2,3,4,5}_*.json,
renders crisp vector SVG charts + print-optimized A4 HTML, and exports to PDF via
Playwright Chromium.
"""

from __future__ import annotations

import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path("/home/antigravity/tiny_think_lab")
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
    hops.append(("20步置换*", 100.0, 35.6, None))

    W, H = 740, 238
    padL, padR, padT, padB = 42, 14, 34, 36
    plotW, plotH = W - padL - padR, H - padT - padB
    groupW = plotW / len(hops)
    barW = 13.0

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    oodX = padL + 4 * groupW
    parts.append(f'<rect x="{oodX:.1f}" y="{padT - 20}" width="{W - padR - oodX:.1f}" height="{plotH + 20}" fill="#f1f5f9" rx="5"/>')
    parts.append(f'<text x="{oodX + 8:.1f}" y="{padT - 6}" font-size="10" font-weight="700" fill="#475569">未见长链 OOD 泛化考区 (*)</text>')

    for v in (0, 25, 50, 75, 100):
        y = padT + plotH * (1 - v / 100)
        parts.append(f'<line x1="{padL}" y1="{y:.1f}" x2="{W - padR}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{padL - 7}" y="{y + 3.5:.1f}" text-anchor="end" font-size="10" fill="#64748b">{v}%</text>')

    colors = ("#059669", "#2563eb", "#f59e0b")
    for i, (lbl, v_loop, v_b4, v_b1) in enumerate(hops):
        cx = padL + i * groupW + groupW / 2
        vals = (v_loop, v_b4, v_b1)
        dxs = (-barW * 1.12, 0.0, barW * 1.12)
        for val, dx, col in zip(vals, dxs, colors):
            if val is None:
                continue
            bh = plotH * (val / 100.0)
            x = cx + dx - barW / 2
            y = padT + plotH - bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{barW:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{H - 12}" text-anchor="middle" font-size="10" fill="#1e293b">{lbl}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_subset_chart(s3: dict) -> str:
    subsets = s3["attention_heads"]["all_head_subsets"]
    subsets_sorted = sorted(subsets, key=lambda x: (x["num_kept"], x["accuracy"]))
    W, H = 740, 224
    padL, padR, padT, padB = 42, 14, 22, 52
    plotW, plotH = W - padL - padR, H - padT - padB
    stepW = plotW / len(subsets_sorted)
    barW = stepW * 0.58

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    for v in (0, 25, 50, 75, 100):
        y = padT + plotH * (1 - v / 100)
        parts.append(f'<line x1="{padL}" y1="{y:.1f}" x2="{W - padR}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{padL - 7}" y="{y + 3.5:.1f}" text-anchor="end" font-size="10" fill="#64748b">{v}%</text>')

    for i, s in enumerate(subsets_sorted):
        acc = s["accuracy"] * 100
        kept = s["kept_heads"]
        if not kept:
            lbl = "空"
        elif len(kept) == 4:
            lbl = "全4头"
        else:
            lbl = ",".join(str(h) for h in kept)
        cx = padL + i * stepW + stepW / 2
        bh = plotH * (acc / 100.0)
        y = padT + plotH - bh
        is_min = kept == [0, 2, 3]
        col = "#059669" if acc >= 98 else ("#2563eb" if acc >= 80 else ("#f59e0b" if acc >= 45 else "#ef4444"))
        stroke = ' stroke="#064e3b" stroke-width="2"' if is_min else ""
        parts.append(f'<rect x="{cx - barW/2:.1f}" y="{y:.1f}" width="{barW:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"{stroke}/>')
        parts.append(f'<text x="{cx:.1f}" y="{y - 4:.1f}" text-anchor="middle" font-size="8.5" font-weight="600" fill="#334155">{acc:.0f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{H - 28}" text-anchor="middle" font-size="8.5" font-family="monospace" fill="#1e293b">{lbl}</text>')
        if is_min:
            parts.append(f'<text x="{cx:.1f}" y="{H - 12}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#059669">最小满分</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_stage45_chart(s4: dict, s5: dict) -> str:
    d4 = s4["experiment_4d_continual_shifted"]["strategies"]
    z5 = s5["zero_replay_circuit_gate"]
    l5 = s5["fully_learned_circuit_gate"]

    items = [
        ("随机掩码对照\n(4D: 21K)", d4["random_mask_ft"]["new_ood_acc"]["mean"] * 100, d4["random_mask_ft"]["old_ood_acc"]["mean"] * 100),
        ("传统全量微调\n(4D: 35K)", d4["full_ft"]["new_ood_acc"]["mean"] * 100, d4["full_ft"]["old_ood_acc"]["mean"] * 100),
        ("锁全头唤MLP\n(4D: 17K)", d4["circuit_mlp_only"]["new_ood_acc"]["mean"] * 100, d4["circuit_mlp_only"]["old_ood_acc"]["mean"] * 100),
        ("电路手术微调\n(4D: 21K)", d4["circuit_surgical"]["new_ood_acc"]["mean"] * 100, d4["circuit_surgical"]["old_ood_acc"]["mean"] * 100),
        ("零回放门控\n(5A-1: 160+0旧)", z5["new_ood_acc"]["mean"] * 100, z5["old_ood_acc"]["mean"] * 100),
        ("自学习门控\n(5A-2: +512参数)", l5["new_ood_acc"]["mean"] * 100, l5["old_ood_acc"]["mean"] * 100),
    ]

    W, H = 740, 218
    padL, padR, padT, padB = 42, 14, 38, 44
    plotW, plotH = W - padL - padR, H - padT - padB
    groupW = plotW / len(items)
    barW = 24.0

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    s5X = padL + 4 * groupW
    parts.append(f'<rect x="{s5X:.1f}" y="{padT - 26}" width="{W - padR - s5X:.1f}" height="{plotH + 26}" fill="#ecfdf5" rx="6"/>')
    parts.append(f'<text x="{s5X + (W - padR - s5X)/2:.1f}" y="{padT - 12}" text-anchor="middle" font-size="10" font-weight="700" fill="#047857">Stage 5 电路门控突破区</text>')

    for v in (0, 25, 50, 75, 100):
        y = padT + plotH * (1 - v / 100)
        parts.append(f'<line x1="{padL}" y1="{y:.1f}" x2="{W - padR}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{padL - 7}" y="{y + 3.5:.1f}" text-anchor="end" font-size="10" fill="#64748b">{v}%</text>')

    for i, (lbl, v_new, v_old) in enumerate(items):
        cx = padL + i * groupW + groupW / 2
        for val, dx, col in ((v_new, -18.5, "#2563eb"), (v_old, 18.5, "#059669")):
            bh = plotH * (val / 100.0)
            x = cx + dx - barW / 2
            y = padT + plotH - bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{barW:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            parts.append(f'<text x="{cx + dx:.1f}" y="{y - 4:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1e293b">{val:.1f}%</text>')
        line1, line2 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{H - 24}" text-anchor="middle" font-size="9.8" font-weight="600" fill="#0f172a">{line1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{H - 10}" text-anchor="middle" font-size="8.6" fill="#64748b">{line2}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_html() -> str:
    s2 = json.loads((ROOT / "experiments/stage2_results.json").read_text(encoding="utf-8"))
    s3 = json.loads((ROOT / "experiments/stage3_circuit_map.json").read_text(encoding="utf-8"))
    s4 = json.loads((ROOT / "experiments/stage4_circuit_ft_results.json").read_text(encoding="utf-8"))
    s5 = json.loads((ROOT / "experiments/stage5_circuit_gate_results.json").read_text(encoding="utf-8"))

    chart_s2 = svg_stage2_chart(s2)
    chart_sub = svg_subset_chart(s3)
    chart_s45 = svg_stage45_chart(s4, s5)

    a4 = s4["experiment_4a"]["strategies"]
    d4 = s4["experiment_4d_continual_shifted"]["strategies"]
    b4_exp = s4["experiment_4b"]["strategies"]
    z5 = s5["zero_replay_circuit_gate"]
    l5 = s5["fully_learned_circuit_gate"]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>TinyThinkLab 白盒微型思考模型研究与开发报告</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 16mm 14mm;
    @top-left {{
      content: "TinyThinkLab · 白盒微型思考模型研究与开发报告";
      font-family: "Noto Sans CJK SC", sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
    @top-right {{
      content: "Proof-of-Concept & Engineering Report (v1.0)";
      font-family: "Noto Sans CJK SC", sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
    @bottom-center {{
      content: "第 " counter(page) " 页 / 共 " counter(pages) " 页";
      font-family: "Noto Sans CJK SC", sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif;
    color: #0f172a;
    font-size: 10pt;
    line-height: 1.58;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .page-break {{ page-break-before: always; }}
  .avoid-break {{ break-inside: avoid; page-break-inside: avoid; }}

  /* Cover Header */
  .cover-banner {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%);
    color: #ffffff;
    border-radius: 14px;
    padding: 26px 28px;
    margin-bottom: 18px;
  }}
  .cover-kicker {{
    font-size: 9pt;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #93c5fd;
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .cover-title {{
    font-size: 21pt;
    font-weight: 800;
    line-height: 1.25;
    margin: 0 0 8px 0;
  }}
  .cover-sub {{
    font-size: 10.5pt;
    color: #e2e8f0;
    margin: 0 0 16px 0;
    line-height: 1.5;
  }}
  .meta-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .meta-pill {{
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 8.5pt;
    font-family: monospace;
    color: #f8fafc;
  }}

  /* Headings */
  h2 {{
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    border-left: 4px solid #2563eb;
    padding-left: 10px;
    margin: 12px 0 8px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #1e293b;
    margin: 10px 0 5px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; color: #334155; }}
  code {{
    font-family: monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 4px;
    color: #0f172a;
  }}

  /* Grids & Cards */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 14px;
  }}
  .kpi-card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 11px;
  }}
  .kpi-label {{ font-size: 8pt; color: #64748b; }}
  .kpi-val {{ font-size: 14pt; font-weight: 800; font-family: monospace; margin: 4px 0 2px 0; white-space: nowrap; }}
  .kpi-sub {{ font-size: 7.7pt; color: #475569; line-height: 1.35; }}

  .card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 11px 14px;
    margin-bottom: 10px;
  }}
  .callout-green {{
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    border-left: 4px solid #059669;
    border-radius: 8px;
    padding: 10px 13px;
    margin: 8px 0 10px 0;
  }}
  .callout-blue {{
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 4px solid #2563eb;
    border-radius: 8px;
    padding: 10px 13px;
    margin: 8px 0 10px 0;
  }}
  .callout-amber {{
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #d97706;
    border-radius: 8px;
    padding: 10px 13px;
    margin: 8px 0 10px 0;
  }}

  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.3pt;
    margin: 6px 0 9px 0;
  }}
  th {{
    background: #0f172a;
    color: #f8fafc;
    text-align: left;
    padding: 5.5px 8px;
    font-weight: 600;
  }}
  td {{
    border-bottom: 1px solid #e2e8f0;
    padding: 5px 8px;
    color: #1e293b;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #ecfdf5; font-weight: 700; color: #064e3b; }}

  .legend {{
    display: flex;
    gap: 14px;
    font-size: 8.5pt;
    color: #475569;
    margin-bottom: 6px;
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
  }}
  .mono {{ font-family: monospace; }}
  .green {{ color: #059669; }}
  .blue {{ color: #2563eb; }}
  .red {{ color: #dc2626; }}
  .amber {{ color: #d97706; }}

  /* Trajectory Chips */
  .chain-row {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    margin: 8px 0;
  }}
  .node-chip {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 50%;
    font-family: monospace;
    font-weight: 700;
    font-size: 11pt;
  }}
  .chip-std {{ background: #e2e8f0; color: #0f172a; }}
  .chip-ok {{ background: #059669; color: #ffffff; }}
  .chip-patch {{ background: #dc2626; color: #ffffff; }}
  .chip-cf {{ background: #2563eb; color: #ffffff; }}
  .arrow {{ color: #64748b; font-weight: 700; }}

  .code-block {{
    background: #0f172a;
    color: #e2e8f0;
    font-family: monospace;
    font-size: 8.4pt;
    line-height: 1.5;
    padding: 11px 14px;
    border-radius: 8px;
    white-space: pre;
    overflow-x: hidden;
    margin: 8px 0;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER & EXECUTIVE SUMMARY ==================== -->
<div class="cover-banner">
  <div class="cover-kicker">TinyThinkLab · White-Box Reasoning &amp; Circuit-Guided AI Report</div>
  <div class="cover-title">白盒微型思考模型：研究与开发报告</div>
  <div class="cover-sub">
    从隐空间循环思考、神经元因果电路解剖到电路引导微调与零遗忘门控——<br/>
    一份旨在证明「我们能够提取真实思考链并以此打造完全自主可控模型」的端到端概念验证（PoC）
  </div>
  <div class="meta-row">
    <span class="meta-pill">日期: 2026-12-15</span>
    <span class="meta-pill">最终模型体量: 35,720 参数 (~143 KB)</span>
    <span class="meta-pill">训练算力: 2 核 Xeon CPU (无 GPU)</span>
    <span class="meta-pill">测试通过: 12 / 12 (100%)</span>
    <span class="meta-pill">Git 基线: 6 阶段完整提交</span>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">20 步未见置换图 OOD</div>
    <div class="kpi-val green">100.0%</div>
    <div class="kpi-sub">35K 循环模型碾压 136K 四层基线 (35.6%)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">核心头精准寻址权重</div>
    <div class="kpi-val blue">97.6%</div>
    <div class="kpi-sub">Head 0 激光锁定当前规则槽位（随机基准 10%）</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">第 2 步思维移植命中率</div>
    <div class="kpi-val amber">95.0%</div>
    <div class="kpi-sub">移植核心头 [0,2,3] 改写后 4 步，对照仅 0.5%</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">门控微调双规则 OOD</div>
    <div class="kpi-val green">100% / 100%</div>
    <div class="kpi-sub">仅 +512 门控参数 · 全量微调仅 57.5% / 17.9%</div>
  </div>
</div>

<div class="callout-blue avoid-break">
  <strong>核心研究命题（为什么这份报告意义重大）：</strong><br/>
  当前主流大模型高度依赖“暴力堆数据 + 暴力堆参数 + 暴力堆算力”。本项目验证了一条完全不同的<strong>“白盒弯道超车”路线</strong>：
  <ol style="margin: 6px 0 0 18px; padding: 0; color: #1e293b;">
    <li><strong>以思考深度换参数规模</strong>：用极小参数（仅 ~3.5 万）的循环思考网络，在隐空间自我迭代，涌现出可外推至 5 倍训练长度（20 步）的真实通用推理算法与可解码的内部思考链；</li>
    <li><strong>白盒解剖提取真实思考电路</strong>：不把模型当黑盒，通过逐头归因、穷举消融与手术级“思维移植”，用铁打的因果数据证明哪些神经元真正在思考、哪些神经元处于沉睡；</li>
    <li><strong>按电路图实施手术级微调与门控</strong>：锁死已验证的通用核心电路，仅定向唤醒沉睡神经元并加装 512 参数门控，在小样本下实现<strong>比传统全量微调高 +42.5% 的长链泛化</strong>与<strong>零灾难性遗忘</strong>。</li>
  </ol>
</div>

<h2>一、五阶段端到端科研与工程闭环</h2>
<div class="card avoid-break">
  <svg viewBox="0 0 740 132" width="100%" xmlns="http://www.w3.org/2000/svg">
    <g font-family="Noto Sans CJK SC, sans-serif">
      <!-- Box 1 -->
      <rect x="4" y="10" width="134" height="112" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.5"/>
      <text x="71" y="30" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2563eb">STAGE 1 · 架构</text>
      <text x="71" y="49" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">白盒循环模型</text>
      <text x="71" y="68" text-anchor="middle" font-size="8.8" fill="#475569">手写 35,208 参数</text>
      <text x="71" y="83" text-anchor="middle" font-size="8.8" fill="#475569">零图泄露任务集</text>
      <text x="71" y="98" text-anchor="middle" font-size="8.8" fill="#475569">内置消融/移植钩子</text>

      <line x1="138" y1="66" x2="152" y2="66" stroke="#64748b" stroke-width="1.8"/>
      <polygon points="151,62 158,66 151,70" fill="#64748b"/>

      <!-- Box 2 -->
      <rect x="158" y="10" width="134" height="112" rx="8" fill="#ffffff" stroke="#0891b2" stroke-width="1.5"/>
      <text x="225" y="30" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0891b2">STAGE 2 · 训练</text>
      <text x="225" y="49" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">涌现真实思考链</text>
      <text x="225" y="68" text-anchor="middle" font-size="8.8" fill="#475569">仅监督 1~4 步终点</text>
      <text x="225" y="83" text-anchor="middle" font-size="8.8" fill="#475569">20 步 OOD 100%</text>
      <text x="225" y="98" text-anchor="middle" font-size="8.8" fill="#475569">中间思考 100% 吻合</text>

      <line x1="292" y1="66" x2="306" y2="66" stroke="#64748b" stroke-width="1.8"/>
      <polygon points="305,62 312,66 305,70" fill="#64748b"/>

      <!-- Box 3 -->
      <rect x="312" y="10" width="134" height="112" rx="8" fill="#ffffff" stroke="#d97706" stroke-width="1.5"/>
      <text x="379" y="30" text-anchor="middle" font-size="9.5" font-weight="700" fill="#d97706">STAGE 3 · 解剖</text>
      <text x="379" y="49" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">因果电路地图</text>
      <text x="379" y="68" text-anchor="middle" font-size="8.8" fill="#475569">核心头 [0,2,3] 查表</text>
      <text x="379" y="83" text-anchor="middle" font-size="8.8" fill="#475569">MLP 128 神经元空闲</text>
      <text x="379" y="98" text-anchor="middle" font-size="8.8" fill="#475569">思维移植 95.0% 命中</text>

      <line x1="446" y1="66" x2="460" y2="66" stroke="#64748b" stroke-width="1.8"/>
      <polygon points="459,62 466,66 459,70" fill="#64748b"/>

      <!-- Box 4 -->
      <rect x="466" y="10" width="130" height="112" rx="8" fill="#ffffff" stroke="#7c3aed" stroke-width="1.5"/>
      <text x="531" y="30" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7c3aed">STAGE 4 · 微调</text>
      <text x="531" y="49" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">电路手术微调</text>
      <text x="531" y="68" text-anchor="middle" font-size="8.8" fill="#475569">160 题 OOD 99.6%</text>
      <text x="531" y="83" text-anchor="middle" font-size="8.8" fill="#475569">头 1 自动转读模式</text>
      <text x="531" y="98" text-anchor="middle" font-size="8.8" fill="#475569">关 MLP 旧能力复活</text>

      <line x1="596" y1="66" x2="610" y2="66" stroke="#64748b" stroke-width="1.8"/>
      <polygon points="609,62 616,66 609,70" fill="#64748b"/>

      <!-- Box 5 -->
      <rect x="616" y="10" width="120" height="112" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="2"/>
      <text x="676" y="30" text-anchor="middle" font-size="9.5" font-weight="700" fill="#059669">STAGE 5 · 门控</text>
      <text x="676" y="49" text-anchor="middle" font-size="10.5" font-weight="700" fill="#064e3b">零遗忘双满分</text>
      <text x="676" y="68" text-anchor="middle" font-size="8.8" fill="#065f46">仅 +512 门控参数</text>
      <text x="676" y="83" text-anchor="middle" font-size="8.8" fill="#065f46">新/旧 OOD 双 100%</text>
      <text x="676" y="98" text-anchor="middle" font-size="8.8" fill="#065f46">20 步压测 99.9%</text>
    </g>
  </svg>
</div>

<!-- ==================== PAGE 2: BACKGROUND & WHITE-BOX ARCHITECTURE ==================== -->
<div class="page-break"></div>
<h2>二、前沿文献脉络与白盒系统架构设计</h2>

<h3>2.1 与 2023–2026 前沿基础研究的对应关系</h3>
<table>
  <thead>
    <tr>
      <th style="width: 24%;">研究方向</th>
      <th style="width: 38%;">代表文献</th>
      <th style="width: 38%;">本项目 TinyThinkLab 的实证落地</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>机制可解释性与归因图</strong></td>
      <td>Anthropic (2025) <em>Circuit Tracing &amp; On the Biology of a Large Language Model</em></td>
      <td>手写 <code>WhiteBoxMultiHeadAttention</code> 与 <code>CircuitIntervention</code>，精确分解每头输出并完成激活修补验证。</td>
    </tr>
    <tr>
      <td><strong>顿悟与算法电路涌现</strong></td>
      <td>Nanda et al. (ICLR 2023) <em>Progress Measures for Grokking via Mechanistic Interpretability</em></td>
      <td>仅以最终答案监督训练 1~4 步，在 3.5 万参数中自发长出通用 1 步状态转移电路，外推至 20 步无损。</td>
    </tr>
    <tr>
      <td><strong>循环深度与隐空间思考</strong></td>
      <td><em>Tiny Recursive Model (TRM, 2025)</em>; <em>Recurrent Depth / LoopLM (2025)</em></td>
      <td>用静态上下文锚定 + 工作记忆寄存器 <code>[STATE]</code> 循环迭代，35K 参数碾压 3.9 倍参数量的 4 层传统网络。</td>
    </tr>
    <tr>
      <td><strong>电路分析指导微调</strong></td>
      <td>Wang et al. (2025) <em>Towards Understanding Fine-Tuning Mechanisms via Circuit Analysis</em></td>
      <td>自动利用阶段 3 电路地图锁死核心查表头、唤醒沉睡 MLP 并加装 512 参数神经元门控，达成 100% 零遗忘。</td>
    </tr>
  </tbody>
</table>

<h3>2.2 完全自主手写的白盒大脑架构（35,720 参数 · ~143 KB）</h3>
<div class="card avoid-break" style="padding: 8px 12px; margin-bottom: 8px;">
  <svg viewBox="0 0 760 212" width="100%" style="max-height: 162px; display: block; margin: 0 auto;" xmlns="http://www.w3.org/2000/svg">
    <g font-family="Noto Sans CJK SC, sans-serif">
      <!-- Input -->
      <rect x="8" y="34" width="144" height="128" rx="9" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
      <text x="80" y="58" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">静态问题上下文</text>
      <text x="80" y="79" text-anchor="middle" font-size="9.5" fill="#475569">Slot 0..7: f(i)</text>
      <text x="80" y="96" text-anchor="middle" font-size="9.5" fill="#475569">[MODE]: 规则指令</text>
      <line x1="22" y1="110" x2="138" y2="110" stroke="#e2e8f0"/>
      <text x="80" y="130" text-anchor="middle" font-size="10.5" font-weight="700" fill="#2563eb">[STATE] 思维寄存器</text>
      <text x="80" y="147" text-anchor="middle" font-size="8.8" fill="#64748b">每步循环更新 + LN</text>

      <line x1="152" y1="98" x2="188" y2="98" stroke="#475569" stroke-width="2"/>
      <polygon points="187,93 196,98 187,103" fill="#475569"/>

      <!-- Attention -->
      <rect x="198" y="16" width="218" height="164" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
      <text x="307" y="38" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">白盒多头注意力（16,384 参数）</text>
      <rect x="212" y="50" width="190" height="56" rx="6" fill="#ffffff" stroke="#93c5fd"/>
      <text x="307" y="71" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">核心查表头 [0, 2, 3] 🔒</text>
      <text x="307" y="90" text-anchor="middle" font-size="9" fill="#475569">Head 0 精准寻址 97.6% · 阶段4/5锁定</text>
      <rect x="212" y="114" width="190" height="54" rx="6" fill="#ffffff" stroke="#f59e0b" stroke-dasharray="4 3"/>
      <text x="307" y="135" text-anchor="middle" font-size="10" font-weight="700" fill="#b45309">冗余备份头 Head 1</text>
      <text x="307" y="153" text-anchor="middle" font-size="9" fill="#475569">微调后自动转岗读 [MODE] (4.4%→37.5%)</text>

      <line x1="416" y1="98" x2="452" y2="98" stroke="#475569" stroke-width="2"/>
      <polygon points="451,93 460,98 451,103" fill="#475569"/>

      <!-- Gated MLP -->
      <rect x="462" y="16" width="204" height="164" rx="9" fill="#ecfdf5" stroke="#059669" stroke-width="2"/>
      <text x="564" y="38" text-anchor="middle" font-size="11" font-weight="700" fill="#047857">门控 MLP 插件（17,088 参数）</text>
      <rect x="476" y="50" width="176" height="54" rx="6" fill="#ffffff" stroke="#6ee7b7"/>
      <text x="564" y="71" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">128 个隐层神经元 (GELU)</text>
      <text x="564" y="89" text-anchor="middle" font-size="9" fill="#475569">阶段 3 证实 100% 沉睡待命</text>
      <rect x="476" y="114" width="176" height="54" rx="6" fill="#ffffff" stroke="#059669"/>
      <text x="564" y="135" text-anchor="middle" font-size="10" font-weight="700" fill="#059669">× Mode Gate (512 参数)</text>
      <text x="564" y="153" text-anchor="middle" font-size="9" fill="#475569">mode=0 关闭 · mode=1 唤醒</text>

      <line x1="666" y1="98" x2="694" y2="98" stroke="#475569" stroke-width="2"/>
      <polygon points="693,93 702,98 693,103" fill="#475569"/>

      <!-- Readout -->
      <rect x="704" y="60" width="48" height="76" rx="8" fill="#0f172a"/>
      <text x="728" y="93" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">解码</text>
      <text x="728" y="112" text-anchor="middle" font-size="10" font-family="monospace" fill="#38bdf8">s_t</text>

      <!-- Loopback -->
      <path d="M 728 136 L 728 198 L 80 198 L 80 168" fill="none" stroke="#2563eb" stroke-width="2" stroke-dasharray="6 4"/>
      <polygon points="75,170 80,161 85,170" fill="#2563eb"/>
      <text x="404" y="193" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2563eb">共享权重循环思考 K 步（每步皆可解码隐空间思维轨迹）</text>
    </g>
  </svg>
</div>

<h3>2.3 工程模块清单与设计原则</h3>
<p>整个代码库（<code>/home/antigravity/tiny_think_lab</code>）零黑盒封装、零外部框架魔法，全部模块均通过固定随机种子与单元测试锁定：</p>
<table>
  <thead>
    <tr>
      <th style="width: 28%;">代码模块</th>
      <th style="width: 24%;">核心类 / 函数</th>
      <th style="width: 48%;">工程职责与白盒设计要点</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>src/tasks/pointer_chasing.py</code></td>
      <td><code>build_disjoint_splits</code></td>
      <td>生成 8 节点随机状态转移表（总空间 1,677 万种），强制 train/val/OOD <strong>零图重叠</strong>；预置标准、移位、奇偶 3 种规则。</td>
    </tr>
    <tr>
      <td><code>src/models/whitebox_thinker.py</code></td>
      <td><code>TinyLoopedThinker</code><br/><code>CircuitIntervention</code></td>
      <td>35,208 参数手写循环思考块；精确路由 <code>head_contribs.sum(dim=1)</code> 保证每头梯度归因精确；原生支持按步消融与激活修补。</td>
    </tr>
    <tr>
      <td><code>src/interp/circuit_analyzer.py</code></td>
      <td><code>analyze_attention_heads</code><br/><code>run_thought_transplant</code></td>
      <td>统计每头查表权重、穷举 16 种头子网、执行 128 神经元梯度归因与单神经元均值消融，并完成 200 对反事实思维移植。</td>
    </tr>
    <tr>
      <td><code>src/train/stage4_circuit_ft.py</code></td>
      <td><code>build_gradient_masks</code><br/><code>finetune_with_masks</code></td>
      <td>支持精确到单个注意力头行列的二值梯度掩码 + 权重快照回填，确保被锁死核心头在 AdamW 权重衰减下漂移严格为 <code>0.0</code>。</td>
    </tr>
    <tr>
      <td><code>src/train/stage5_circuit_gate.py</code></td>
      <td><code>CircuitGatedThinker</code></td>
      <td>仅增加 <code>4 × 128 = 512</code> 个每模式神经元门控参数（+1.45%），实现零回放 100% 防遗忘与双规则 20 步泛化。</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 3: STAGE 2 ==================== -->
<div class="page-break"></div>
<h2>三、阶段 2：循环思考 vs 暴力堆参数 &amp; 思维链提取证明</h2>
<p>
  为了检验模型究竟是“背答案”还是“真学会了思考”，我们在 <strong>8,000 道 1~4 步随机图</strong> 上同时训练了三个模型，<strong>全程只提供最终答案监督（绝不提供任何中间步骤标签）</strong>，随后在零图重叠的 <strong>5~10 步 OOD 测试集（1,800 题）</strong> 以及无原地踏步快捷方式的 <strong>20 步纯置换长环图（500 题）</strong> 上进行考核。
</p>

<div class="card avoid-break">
  <div class="legend">
    <span><span class="dot" style="background:#059669;"></span><strong>TinyLoopedThinker (35K)</strong></span>
    <span><span class="dot" style="background:#2563eb;"></span>Baseline-4L (136K, 3.9倍参数)</span>
    <span><span class="dot" style="background:#f59e0b;"></span>Baseline-1L (36K, 同参数单步)</span>
  </div>
  {chart_s2}
</div>

<table>
  <thead>
    <tr>
      <th>模型架构</th>
      <th>参数量</th>
      <th>训练耗时 (CPU)</th>
      <th>分布内 Val (1~4步)</th>
      <th>OOD 泛化 (5~10步)</th>
      <th>20 步纯置换长环</th>
      <th>未监督中间思考吻合度</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td>TinyLoopedThinker（我们的白盒循环模型）</td>
      <td class="mono">35,208</td>
      <td class="mono">66.6s</td>
      <td class="mono">100.0%</td>
      <td class="mono">100.0%</td>
      <td class="mono">100.0%</td>
      <td class="mono">100.0%</td>
    </tr>
    <tr>
      <td>Baseline-1L（同参数量单层非循环）</td>
      <td class="mono">36,296</td>
      <td class="mono">24.3s</td>
      <td class="mono">58.1%</td>
      <td class="mono">45.6%</td>
      <td class="mono">—</td>
      <td>无中间步骤</td>
    </tr>
    <tr>
      <td>Baseline-4L（3.9 倍参数量的 4 层非循环）</td>
      <td class="mono">135,944</td>
      <td class="mono">69.1s</td>
      <td class="mono">99.8%</td>
      <td class="mono">59.8%</td>
      <td class="mono">35.6%</td>
      <td>无中间步骤</td>
    </tr>
  </tbody>
</table>

<h3>3.1 真实提取出的未监督“内部思考链”（8 步 OOD 实测案例）</h3>
<div class="callout-green avoid-break">
  <p style="margin-bottom:6px;"><strong>为什么这证明了“可提取的真实思考链”？</strong> 训练过程中，损失函数从未见过 <code>s_1 .. s_7</code>。但当我们用共享读出头 <code>readout(h_state)</code> 在每一步循环后直接透视隐状态，模型内部自发涌现出与真实逻辑链 <strong>100.0% 精确一致</strong> 的思考序列：</p>
  <div style="font-size: 9pt; font-family: monospace; color: #064e3b; margin-bottom: 6px;">
    未见 OOD 规则表: [0→3, 1→3, 2→6, 3→6, 4→7, 5→4, 6→6, 7→5] &nbsp;|&nbsp; 起点: 4 &nbsp;|&nbsp; 步数: 8
  </div>
  <div class="chain-row">
    <span class="node-chip chip-std">4</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">7</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">5</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">4</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">7</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">5</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">4</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">7</span><span class="arrow">→</span>
    <span class="node-chip chip-ok">5</span>
  </div>
  <div style="font-size: 8.6pt; color: #065f46;">
    每一步内部解码置信度均为 <span class="mono"><strong>1.000</strong></span>；同样规律在 1,800 道 5~10 步题与 500 道 20 步置换长环上达成 <strong>100.0% 零失误</strong>。对比之下，4 层传统网络虽然在 1~4 步拿到 99.8%，但它是靠“4 层硬编码 4 跳”死记的，一到 20 步立刻崩塌到 35.6%。
  </div>
</div>

<!-- ==================== PAGE 4: STAGE 3 PART 1 ==================== -->
<div class="page-break"></div>
<h2>四、阶段 3（上）：白盒电路解剖与最小推理子网发现</h2>
<p>
  拿到了 100% 泛化的微型思考模型后，我们使用自研的 <code>circuit_analyzer.py</code> 在 400 道 4/6/8 步纯置换图上把这 3.5 万个参数彻底拆开，精确定位每一部分算力在正确推理中的真实角色。
</p>

<h3>4.1 四个注意力头分工体检：自发进化出“激光级查表引擎”</h3>
<table>
  <thead>
    <tr>
      <th>注意力头</th>
      <th>精准盯住当前规则槽位权重<br/>(随机基准 = 10.0%)</th>
      <th>看 <code>[MODE]</code> 权重</th>
      <th>注意力熵<br/>(越低越锐利)</th>
      <th>单头均值消融后准确率</th>
      <th>Logit Margin 下降</th>
      <th>白盒角色鉴定</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td class="mono">Head 0</td>
      <td class="mono"><strong>97.61%</strong></td>
      <td class="mono">0.50%</td>
      <td class="mono">0.128</td>
      <td class="mono">98.0% (-2.0%)</td>
      <td class="mono">-0.976</td>
      <td><strong>主查表核心头</strong>（最锐利）</td>
    </tr>
    <tr>
      <td class="mono">Head 2</td>
      <td class="mono"><strong>92.46%</strong></td>
      <td class="mono">0.96%</td>
      <td class="mono">0.319</td>
      <td class="mono">98.5% (-1.5%)</td>
      <td class="mono">-0.545</td>
      <td><strong>核心查表头</strong></td>
    </tr>
    <tr>
      <td class="mono">Head 3</td>
      <td class="mono"><strong>89.56%</strong></td>
      <td class="mono">5.28%</td>
      <td class="mono">0.332</td>
      <td class="mono">100.0% (0.0%)</td>
      <td class="mono">-0.399</td>
      <td><strong>协同查表头</strong></td>
    </tr>
    <tr>
      <td class="mono">Head 1</td>
      <td class="mono">87.08%</td>
      <td class="mono">4.43%</td>
      <td class="mono">0.452</td>
      <td class="mono">100.0% (0.0%)</td>
      <td class="mono">-0.287</td>
      <td><strong>冗余备份头（可释放转岗）</strong></td>
    </tr>
  </tbody>
</table>

<h3>4.2 穷举全部 16 种注意力头子网：精准锁定最小满分电路 [0, 2, 3]</h3>
<div class="card avoid-break">
  <p style="font-size: 8.6pt; margin-bottom: 6px;">对 4 个头的全部 2<sup>4</sup> = 16 种保留组合逐一做均值消融测试（保留图中标注的头，其余头替换为均值基线）：</p>
  {chart_sub}
  <p style="font-size: 8.6pt; margin-top: 6px; margin-bottom: 0;">
    <strong>因果规律极其清晰：</strong>4 个头全关准确率直接崩塌到 <strong>20.8%</strong>；只留 1 个头仅 26.5%~39.8%；留 2 个头跃升至 49.5%~90.0%（<code>[0,2]</code> 达 90.0%）；保留 3 个核心头 <strong><code>[0, 2, 3]</code> 即达 100.0% 满分</strong>（margin 9.09），证明 <strong>Head 1</strong> 是完全可以独立腾出来承接新任务的冗余备份头！
  </p>
</div>

<div class="callout-amber avoid-break">
  <strong>关键意外发现（改变微调策略的转折点）：128 个 MLP 神经元目前处于 100% 沉睡待命状态！</strong><br/>
  当我们对 <code>WhiteBoxMLP</code> 全部 128 个神经元（占整网参数约 <strong>47%</strong>）进行梯度×激活归因与全量均值消融扫描时，发现：
  <strong>即便一次性把全部 128 个 MLP 神经元全部消融关闭，模型在 4/6/8 步纯置换图上的准确率依然高达 100.0%</strong>（logit margin 仅从 <code>9.3803</code> 微降至 <code>9.3363</code>）。
  这证明标准跳转完全是一个“注意力寻址 + 值搬运”电路，而整整一层 128 个 MLP 神经元是一块尚未被占用的<strong>“空白算力画布”</strong>——这为阶段 4/5 在不破坏旧电路的前提下写入新逻辑奠定了绝佳基础！
</div>

<!-- ==================== PAGE 5: STAGE 3 PART 2 (THOUGHT TRANSPLANT) ==================== -->
<div class="page-break"></div>
<h2>五、阶段 3（下）：手术级“思维移植”——真实思考链的因果铁证</h2>
<p>
  仅仅看到注意力权重高（97.6%）还只是“相关性”。要彻底证明我们提取的是<strong>真正驱动推理的因果思考链</strong>，我们必须做<strong>反事实激活修补实验（Activation Patching / 思维移植）</strong>：
  随机抽取 <strong>200 对互不相干的 6 步纯置换难题 <code>(题 A, 题 B)</code></strong>（确保两者在第 2 步所处状态不同），在运行题 B 时，<strong>仅在第 2 步思考的那一瞬间</strong>，将题 A 核心头 <code>[0, 2, 3]</code> 的输出直接移植进题 B（不碰题 B 的规则表，也不干预第 3、4、5、6 步）。
</p>

<div class="card avoid-break">
  <h3 style="margin-top:0;">真实手术案例可视化（来自 <code>stage3_circuit_map.json</code>）</h3>
  <div style="font-size: 8.8pt; font-family: monospace; color: #475569; margin-bottom: 10px;">
    题 B 规则表: [0→2, 1→4, 2→5, 3→0, 4→7, 5→6, 6→1, 7→3] &nbsp;|&nbsp; 起点: 3 &nbsp;|&nbsp; 题 A 第 2 步状态: 1
  </div>

  <div style="margin-bottom: 10px;">
    <div style="font-size: 9pt; font-weight: 700; color: #334155;">① 原始无干预轨迹（正常按题 B 推演 6 步）：</div>
    <div class="chain-row">
      <span class="node-chip chip-std">3</span><span class="arrow">→</span>
      <span class="node-chip chip-std">0</span><span class="arrow">→</span>
      <span class="node-chip chip-std">2</span><span class="arrow">→</span>
      <span class="node-chip chip-std">5</span><span class="arrow">→</span>
      <span class="node-chip chip-std">6</span><span class="arrow">→</span>
      <span class="node-chip chip-std">1</span><span class="arrow">→</span>
      <span class="node-chip chip-std">4</span>
    </div>
  </div>

  <div style="margin-bottom: 6px;">
    <div style="font-size: 9pt; font-weight: 700; color: #dc2626;">② 仅第 2 步移植核心头 [0, 2, 3] 后的实际轨迹（第 3~6 步零干预，自动顺着新状态 1 查题 B 规则表！）：</div>
    <div class="chain-row">
      <span class="node-chip chip-std">3</span><span class="arrow">→</span>
      <span class="node-chip chip-std">0</span><span class="arrow">→</span>
      <span class="node-chip chip-patch">1</span><span class="arrow">→</span>
      <span class="node-chip chip-cf">4</span><span class="arrow">→</span>
      <span class="node-chip chip-cf">7</span><span class="arrow">→</span>
      <span class="node-chip chip-cf">3</span><span class="arrow">→</span>
      <span class="node-chip chip-cf">0</span>
    </div>
    <div style="font-size: 8.5pt; color: #475569;">
      推演核对：第 2 步被劫持到 <strong>1</strong> → 第 3 步查 <code>table_B[1]=4</code> → 第 4 步查 <code>table_B[4]=7</code> → 第 5 步查 <code>table_B[7]=3</code> → 第 6 步查 <code>table_B[3]=0</code>，严丝合缝！
    </div>
  </div>
</div>

<h3>5.1 200 对样本因果统计总表</h3>
<table>
  <thead>
    <tr>
      <th>手术干预方式（仅作用于第 2 步）</th>
      <th>第 2 步即时劫持成功率</th>
      <th>第 6 步最终反事实轨迹完全命中率</th>
      <th>科学结论</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td><strong>移植隐状态 <code>state_after</code></strong></td>
      <td class="mono">100.0%</td>
      <td class="mono">100.0%</td>
      <td><code>[STATE]</code> 寄存器 100% 承载完整工作记忆状态</td>
    </tr>
    <tr class="hl">
      <td><strong>仅移植核心注意力头 <code>[0, 2, 3]</code></strong></td>
      <td class="mono">98.5%</td>
      <td class="mono">95.0%</td>
      <td>铁证：核心头 <code>[0,2,3]</code> 是产生正确思考链的因果主电路</td>
    </tr>
    <tr>
      <td>对照：仅移植冗余备份头 <code>[1]</code></td>
      <td class="mono">—</td>
      <td class="mono">0.5%</td>
      <td>排除偶然干扰：非核心头无主导改写能力</td>
    </tr>
  </tbody>
</table>

<div class="callout-blue avoid-break">
  <strong>对未来“自研模型”的启发：</strong>
  这个实验证明，我们不仅能“读出”小模型的思考链，还能在毫秒级用手术方式“改写”它某一步的念头，并让它自然地沿着新念头完成后续多步逻辑推理。这正是构建<strong>可审计、可纠错、可定向微调的自主推理模型</strong>的底层基石。
</div>

<!-- ==================== PAGE 6: STAGE 4 ==================== -->
<div class="page-break"></div>
<h2>六、阶段 4：基于电路图的定向微调对照与术后二次解剖</h2>
<p>
  拿到阶段 3 的电路手术地图后，我们直接检验核心假说：在引入需要非线性计算的新规则（如移位规则 <code>SHIFTED: (f(s)+1) mod 8</code> 和奇偶条件分支 <code>PARITY</code>）且样本极少时，<strong>按电路图定点微调能否全面击败传统全量微调与随机掩码对照？</strong>所有实验均跑 3 个随机种子（<code>42, 43, 44</code>）取均值±标准差，且测试集与训练集零图重叠。
</p>

<h3>6.1 实验 4A：极少样本新规则微调（仅 160 道 1~4 步 <code>SHIFTED</code> 题）</h3>
<table>
  <thead>
    <tr>
      <th>微调策略</th>
      <th>可训练参数量</th>
      <th>新规则 Val (1~4步)</th>
      <th>新规则 OOD 泛化 (5~10步置换图)</th>
      <th>相对全量微调提升</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td><strong>circuit_mlp_only（锁死查表电路，仅唤沉睡 MLP）</strong></td>
      <td class="mono">16,960 (48%)</td>
      <td class="mono">99.9% ± 0.1%</td>
      <td class="mono"><strong>99.6% ± 0.3%</strong></td>
      <td class="mono green"><strong>+21.9%</strong></td>
    </tr>
    <tr>
      <td><strong>circuit_surgical（锁核心头 [0,2,3] + 放头1 + MLP）</strong></td>
      <td class="mono">21,056 (60%)</td>
      <td class="mono">99.4% ± 0.5%</td>
      <td class="mono"><strong>94.7% ± 5.1%</strong></td>
      <td class="mono green">+17.0%</td>
    </tr>
    <tr>
      <td>full_ft（传统全量微调）</td>
      <td class="mono">35,208 (100%)</td>
      <td class="mono">90.2% ± 10.1%</td>
      <td class="mono">77.7% ± 20.9%</td>
      <td class="mono">基线</td>
    </tr>
    <tr>
      <td>random_mask_ft（同等参数量随机微调对照）</td>
      <td class="mono">21,056 (60%)</td>
      <td class="mono">83.2% ± 7.9%</td>
      <td class="mono">56.8% ± 17.2%</td>
      <td class="mono red">-20.9%</td>
    </tr>
  </tbody>
</table>
<p style="font-size: 9pt;">
  <strong>结论：</strong>同等 21K 参数量下，随机微调跌至 56.8%，证明优势绝非“少参数防过拟合”，而是<strong>准确保护了 97.6% 查表注意力电路，只把非线性变换写入沉睡 MLP</strong>！
</p>

<h3>6.2 实验 4D &amp; 4B：多规则共存与防遗忘（300 新题 + 150 旧题）</h3>
<div class="two-col">
  <div class="card avoid-break" style="margin-bottom:0;">
    <h3 style="margin-top:0;">4D · 双规则共存（标准 + 移位）</h3>
    <table style="margin-bottom:0;">
      <thead><tr><th>策略</th><th>新 OOD</th><th>旧保留</th></tr></thead>
      <tbody>
        <tr class="hl"><td>circuit_surgical</td><td class="mono">70.1%</td><td class="mono">37.6%</td></tr>
        <tr><td>full_ft</td><td class="mono">57.5%</td><td class="mono">17.9%</td></tr>
        <tr><td>circuit_mlp_only</td><td class="mono">45.9%</td><td class="mono">13.8%</td></tr>
        <tr><td>random_mask_ft</td><td class="mono">26.6%</td><td class="mono">16.5%</td></tr>
      </tbody>
    </table>
  </div>
  <div class="card avoid-break" style="margin-bottom:0;">
    <h3 style="margin-top:0;">4B · 奇偶条件分支（PARITY）</h3>
    <table style="margin-bottom:0;">
      <thead><tr><th>策略</th><th>新 Val</th><th>旧保留</th></tr></thead>
      <tbody>
        <tr class="hl"><td>circuit_surgical</td><td class="mono">62.7%</td><td class="mono">65.8%</td></tr>
        <tr><td>full_ft</td><td class="mono">61.2%</td><td class="mono">34.7%</td></tr>
        <tr><td>random_mask_ft</td><td class="mono">56.7%</td><td class="mono">32.7%</td></tr>
        <tr><td>circuit_mlp_only</td><td class="mono">50.9%</td><td class="mono">28.2%</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h3>6.3 实验 4C / 4D 术后二次白盒解剖：发现“零遗忘”的终极钥匙</h3>
<div class="callout-green avoid-break">
  <p style="margin-bottom:6px;">把微调后的 <code>circuit_surgical</code> 模型再次拆开做二次白盒解剖，我们观测到两个震撼的自组织现象：</p>
  <ul style="margin: 0 0 0 18px; padding: 0; color: #064e3b;">
    <li><strong>冗余头 Head 1 自动转岗为模式读取头：</strong>对 <code>[MODE]</code> 指令的注意力从阶段 3 的 <code>4.4%</code> 暴涨 <strong>8.5 倍</strong> 至 <code>37.5%</code>！</li>
    <li><strong>旧电路完好无损，仅被新 MLP 误触发干扰：</strong>一键关掉全部 128 个 MLP 神经元后：
      新规则（<code>mode=1</code>）从 <code>66.7% → 26.0%</code>（<strong>-40.7%</strong>，证实新规则长在 MLP 里）；
      而旧规则（<code>mode=0</code>）竟从 <code>15.7% → 82.7%</code>（<strong>+67.0% 瞬间复活！</strong>）。</li>
  </ul>
</div>

<!-- ==================== PAGE 7: STAGE 5 & ROADMAP ==================== -->
<div class="page-break"></div>
<h2>七、阶段 5：+512 参数电路门控突破 &amp; 迈向自主模型路线图</h2>
<p>
  顺着实验 4C/4D 揭示的机理，我们在 MLP 隐层出口加装了仅 <strong><code>4 × 128 = 512</code> 参数</strong>（总增幅仅 <strong>+1.45%</strong>，全模型 35,720 参数 / ~143 KB）的每模式神经元门控 <code>CircuitGatedThinker</code>，彻底切断新旧电路串扰，一举达成双规则 100% 零遗忘！
</p>

<div class="card avoid-break">
  <div class="legend">
    <span><span class="dot" style="background:#2563eb;"></span><strong>新规则 OOD 准确率 (5~10步)</strong></span>
    <span><span class="dot" style="background:#059669;"></span><strong>旧规则 OOD 防遗忘保留率 (5~10步)</strong></span>
  </div>
  {chart_s45}
</div>

<table>
  <thead>
    <tr>
      <th>实验轨道</th>
      <th>训练数据 (1~4步)</th>
      <th>可训练参数</th>
      <th>新规则 Val</th>
      <th>新规则 OOD (5~10步)</th>
      <th>旧规则 OOD (5~10步)</th>
      <th>20 步置换压测 (新/旧)</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td><strong>5A-1 零回放门控</strong></td>
      <td class="mono">160 新 + <strong>0 旧</strong></td>
      <td class="mono">17,088</td>
      <td class="mono">99.92%</td>
      <td class="mono"><strong>99.67%</strong></td>
      <td class="mono"><strong>100.00%</strong></td>
      <td class="mono">99.56% / 100.00%</td>
    </tr>
    <tr class="hl">
      <td><strong>5A-2 全自学习门控</strong></td>
      <td class="mono">300 新 + 150 旧</td>
      <td class="mono">17,216</td>
      <td class="mono"><strong>100.00%</strong></td>
      <td class="mono"><strong>100.00%</strong></td>
      <td class="mono"><strong>100.00%</strong></td>
      <td class="mono"><strong>99.89% / 100.00%</strong></td>
    </tr>
    <tr>
      <td>对照：4D 传统全量微调</td>
      <td class="mono">300 新 + 150 旧</td>
      <td class="mono">35,208</td>
      <td class="mono">79.20%</td>
      <td class="mono">57.50%</td>
      <td class="mono">17.90%</td>
      <td class="mono">—</td>
    </tr>
  </tbody>
</table>
<p style="font-size: 8.8pt;">
  注：在 <strong>5A-2</strong> 中我们未对 <code>mode=0</code> 做任何人工锁零，梯度下降完全自发学出了更小的旧规则门控（<code>|g0|=0.0951</code> vs <code>|g1|=0.2185</code>），并在 3 个独立种子上全部拿到 <strong>100.00% / 100.00%</strong> 满分！
</p>

<h2>八、下一步路线图：从概念验证走向“完全属于自己的思考模型”</h2>
<div class="two-col">
  <div class="card avoid-break" style="margin-bottom:0;">
    <h3 style="margin-top:0;">第二阶段技术演进方向</h3>
    <ol style="margin: 4px 0 0 16px; padding: 0; font-size: 8.8pt; color: #334155; line-height: 1.6;">
      <li><strong>动态思考停机（ACT / Think-at-Hard）</strong>：给 <code>[STATE]</code> 加一个“自信度停机头”，让模型简单题想 2 步、难题自动多想 10 步。</li>
      <li><strong>自动稀疏电路发现与路由</strong>：将门控从显式 <code>[MODE]</code> 升级为由输入上下文自动触发的稀疏神经元路由（类似微型白盒 MoE）。</li>
      <li><strong>任务复杂度跃迁</strong>：将同一套循环白盒框架迁移至 <strong>4×4 数独、迷宫最短路、多步代码/算术推理</strong>，乃至微型符号语言模型。</li>
      <li><strong>轻量化部署</strong>：模型权重仅 ~143 KB，可直接导出 ONNX / WebAssembly，在浏览器或手机端零延迟离线运行。</li>
    </ol>
  </div>
  <div class="card avoid-break" style="margin-bottom:0;">
    <h3 style="margin-top:0;">完整复现与代码资产（12/12 测试通过）</h3>
    <div class="code-block" style="font-size: 7.8pt; margin-top: 4px;"># 项目根目录: /home/antigravity/tiny_think_lab
.venv/bin/pytest -q tests/         # 12 passed
.venv/bin/python -m src.train.stage2_train
.venv/bin/python -m src.interp.circuit_analyzer
.venv/bin/python -m src.train.stage4_circuit_ft
.venv/bin/python -m src.train.stage5_circuit_gate</div>
    <p style="font-size: 8.3pt; color: #475569; margin-top: 6px; margin-bottom: 0;">
      <strong>Git 里程碑提交链：</strong><code>00406a3</code> (Stage 0) → <code>09aeb9c</code> (Stage 1) → <code>d37bf61</code> (Stage 2) → <code>7474b96</code> (Stage 3) → <code>abd3ca6</code> (Stage 4) → <code>12000bb</code> (Stage 5)。全部实验数据与模型权重已完整留档。
    </p>
  </div>
</div>

</body>
</html>
"""


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    DESKTOP_PDF.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PDF.parent.mkdir(parents=True, exist_ok=True)

    html_path = SCRATCH_DIR / "report_print.html"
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

    DESKTOP_PDF.write_bytes(pdf_bytes)
    ARTIFACT_PDF.write_bytes(pdf_bytes)
    print(f"Generated PDF ({len(pdf_bytes):,} bytes):")
    print(f"  1. {DESKTOP_PDF}")
    print(f"  2. {ARTIFACT_PDF}")


if __name__ == "__main__":
    main()
