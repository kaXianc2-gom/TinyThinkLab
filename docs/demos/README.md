# Interactive Browser Sandboxes

This directory contains three self-contained HTML5 visualizers corresponding to the `v5.0`, `v5.5`, and `v6.0` environments (also hosted live via [GitHub Pages](https://kaxianc2-gom.github.io/TinyThinkLab/)):

- [`v5_0_homeostatic_creature.html`](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_0_homeostatic_creature.html) — Single-agent shifting-law survival and epistemic curiosity.
- [`v5_5_thought_chain.html`](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_5_thought_chain.html) — Two-step delayed-gratification planning (`-6` charging cost -> `+52` unlock) and external symbol grounding (`SIG_PING` vs `SIG_WARN`).
- [`v6_0_social_language.html`](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v6_0_social_language.html) — Dual-agent asymmetric perception and zero-dictionary emergent signaling.

## Methodological Note (Important)

The live interactive simulations inside these `.html` files run lightweight **client-side JavaScript approximations** (tabular / EMA belief trackers) so they render smoothly in any browser without a Python backend.

**All quantitative results, tables, and p-values reported in the README and Technical Report are generated strictly by the PyTorch neural network implementations** in `src/v5/` and `src/v6/`, whose raw logs are saved in `experiments/`. The embedded benchmark tables inside the HTML files display verified PyTorch numbers; the live canvas is intended purely as a transparent pedagogical sandbox for exploring interventions (inverting world laws, toggling circuit isolation, or muting channels).
