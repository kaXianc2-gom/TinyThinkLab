# Interactive Browser Sandboxes / 在线 HTML5 交互沙盒

This directory contains three self-contained bilingual (English / 中文) HTML5 visualizers corresponding to the `v5.0`, `v5.5`, and `v6.0` environments, hosted live via [GitHub Pages](https://kaxianc2-gom.github.io/TinyThinkLab/):

本目录包含对应 `v5.0`、`v5.5` 与 `v6.0` 环境的三个纯前端双语（中/英一键切换）HTML5 交互可视化沙盒，已通过 [GitHub Pages](https://kaxianc2-gom.github.io/TinyThinkLab/?lang=zh) 在线托管：

- **`v5_0_homeostatic_creature.html`** ([English](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_0_homeostatic_creature.html?lang=en) | [中文](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_0_homeostatic_creature.html?lang=zh)) — Single-agent shifting-law survival and epistemic curiosity / 单生命体法则反转生存与认知好奇心。
- **`v5_5_thought_chain.html`** ([English](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_5_thought_chain.html?lang=en) | [中文](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_5_thought_chain.html?lang=zh)) — Two-step delayed-gratification planning (`-6` charging cost -> `+52` unlock) and external symbol grounding (`SIG_PING` vs `SIG_WARN`) / 延迟满足两步思考链与外部无词典信号接地。
- **`v6_0_social_language.html`** ([English](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v6_0_social_language.html?lang=en) | [中文](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v6_0_social_language.html?lang=zh)) — Dual-agent asymmetric perception and zero-dictionary emergent signaling / 双生命体不对称感知与零词典涌现通信。

## Methodological Note / 方法学说明

The live interactive simulations inside these `.html` files run lightweight **client-side JavaScript approximations** (tabular / EMA belief trackers) so they render smoothly in any browser without a Python backend.

**All quantitative results, tables, and p-values reported in the README and Technical Report are generated strictly by the PyTorch neural network implementations** in `src/v5/` and `src/v6/`, whose raw logs are saved in `experiments/`. The embedded benchmark tables inside the HTML files display verified PyTorch numbers; the live canvas is intended purely as a transparent pedagogical sandbox for exploring interventions (inverting world laws, toggling circuit isolation, or muting channels).
