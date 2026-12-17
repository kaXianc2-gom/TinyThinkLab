# TinyThinkLab

**English** | **[简体中文](README_zh-CN.md)**

**A zero-GPU, CPU-reproducible white-box lab for mechanistic interpretability, circuit-isolated continual learning, active inference, and emergent communication**

[![CI](https://github.com/kaXianc2-gom/TinyThinkLab/actions/workflows/ci.yml/badge.svg)](https://github.com/kaXianc2-gom/TinyThinkLab/actions/workflows/ci.yml)
[![Live Demos](https://img.shields.io/badge/GitHub%20Pages-Live%20Demos-0891b2)](https://kaxianc2-gom.github.io/TinyThinkLab/?lang=en)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](#5-repository-layout--reproduction-guide)

> **Try Online (No Installation Required)**: [GitHub Pages Portal](https://kaxianc2-gom.github.io/TinyThinkLab/?lang=en) · [v5.0 Homeostatic Creature Sandbox](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_0_homeostatic_creature.html?lang=en) · [v5.5 Delayed-Gratification Thought Chain Sandbox](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_5_thought_chain.html?lang=en) · [v6.0 Dual-Agent Emergent Language Sandbox](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v6_0_social_language.html?lang=en) · [Technical Report (PDF)](https://kaxianc2-gom.github.io/TinyThinkLab/TinyThinkLab_Technical_Report.pdf)

---

## 1. Motivation & Philosophy

This project did not start from a paper outline; it started from three simple, bottom-up doubts.

Modern large language models rely on massive static corpora, large-scale compute, and post-training preference alignment (RLHF), and they excel at open-ended tasks. Working without a local GPU and outside the compute arms race, we kept asking three more foundational questions:

1. **Can we open the black box and watch "thinking" happen neuron by neuron?**
   When a model succeeds at multi-step reasoning, is it merely memorizing lookup patterns, or has it formed a traceable, intervenable latent computation chain? When new rules arrive, can we surgically update only the relevant circuit without damaging old memories?
2. **Are persona and judgment distorted by post-training preference alignment?**
   While auditing open-source instruction-tuned models, we directly caught a model contradicting itself under misleading arithmetic prompts (*"Yes, your calculation is right. 17×6=102, not 112"* — known in the literature as *RLHF sycophancy*). This motivated comparing a Pure Base model against its Instruct counterpart to disentangle pretraining knowledge from alignment artifacts.
3. **If we drop LLMs and static supervised datasets (SFT) altogether, where else can intelligence emerge?**
   After fine-tuning a 1.5B Pure Base model in `v4.5`, we paused and reflected: curating template datasets to fine-tune an LLM still walks the same path of static statistical fitting. Inspired by **homeostatic drive** (Damasio), **active inference & the free-energy principle** (Friston), and **global workspace theory** (Dehaene), we made an experimental pivot (`v5.0 → v6.0`): placing white-box neural networks of only a few thousand parameters into a **continuously energy-draining causal world whose laws invert without warning**, with zero text and zero supervised labels, to test whether real metabolic stakes can drive multi-step delayed-gratification planning, zero-forgetting circuit switching, and zero-dictionary emergent communication between two asymmetrically perceiving agents.

**An Honest Statement on Consciousness Boundaries**
Throughout our code and report, we strictly distinguish **Functional Agency** from **Subjective Experience (Qualia / Consciousness)**. The `v5.0–v6.0` experiments verify homeostatically driven online world models, epistemic uncertainty calibration, and emergent signaling protocols in low-dimensional symbolic grids — this **does not** claim or prove human-like subjective consciousness. This repository makes no claims of "AGI breakthroughs" or "world firsts"; instead, it offers a **transparent, falsifiable empirical record that anyone can reproduce in minutes on an ordinary CPU**.

---

## 2. Related Work & Positioning

All four directions explored here have active academic literature across 2018–2026. The contribution of this repository is compressing them into ultra-small, inspectable models with automated mechanistic unit tests and candid failure analyses for independent researchers and learners:

- **Looped-Depth Reasoning & Latent Chains of Thought (`v1.0`)**: Builds on Universal Transformers (Dehghani et al., 2018), Looped Transformers (Giannou et al., 2023; Saunshi et al., 2025), and 2026 mechanistic analyses of looped reasoning (*LoopFormer*, ICLR 2026; arXiv:2604.07822; arXiv:2604.11791).
- **Causal Activation Patching & Subspace Continual Learning (`v1.0 Stage 3–5`, `v5.5`)**: Connects to Activation Patching / Mechanistic Interpretability (Meng et al., 2022; Nanda et al., 2023), mask-isolated continual learning (PackNet, Mallya & Lazebnik, 2018; EWC, Kirkpatrick et al., 2017), and 2026 forgetting mechanism studies (arXiv:2601.18699).
- **RLHF Sycophancy & Pure-Base Comparisons (`v3.0–v4.5`)**: Relates to empirical RLHF sycophancy studies (Sharma et al., 2024) and EMNLP 2026 investigations into how post-training reshapes sycophantic representations (*Addressivity and Sycophancy in LLMs*, EMNLP 2026; arXiv:2610.22937).
- **Active Inference & Multi-Agent Emergent Communication (`v5.0–v6.0`)**: Grounded in Expected Free Energy active inference (Parr, Pezzulo & Friston, 2022; Namjoshi, 2026) and anti-collapse inductive biases for emergent communication (Eccles et al., NeurIPS 2019).

---

## 3. Summary of Empirical Results

Full derivations, hyperparameters, and verbatim qualitative transcripts are available in the formal report: [docs/TinyThinkLab_Technical_Report.pdf](docs/TinyThinkLab_Technical_Report.pdf) (generated via [scripts/generate_pdf_report.py](scripts/generate_pdf_report.py)). All quantitative numbers below come directly from `experiments/*.json`, and all multi-seed comparisons use **exact two-sided Fisher–Pitman permutation tests** (for $n=5$, the theoretical minimum exact $p = 2/\binom{10}{5} = 0.00794$).

### 3.1 Looped Latent Reasoning Circuits & Zero-Forgetting Gating (`v1.0`)
Trained on a zero-graph-overlap 8-node pointer-chasing task with supervision only on 1–4 step final answers using a 35,208-parameter looped Transformer ([`TinyLoopedThinker`](src/models/whitebox_thinker.py)):

| Stage | Comparison & Protocol | Empirical Result |
|---|---|---|
| Length Generalization (Stage 2) | `TinyLoopedThinker` (35.2K) vs. 4-layer feed-forward baseline (136.4K, 3.9× params) | 20-step unseen permutation-cycle accuracy **100.0%** vs. **35.6%**; per-step linear-probe latent decoding 100.0% |
| Causal Surgery (Stage 3) | Patching core heads `[0, 2, 3]` vs. redundant head `[1]` at step 2 across 200 6-step pairs | Step-6 counterfactual trajectory hit rate **95.0%** vs. **0.5%**; ablating all 128 MLP neurons preserves 100.0% task accuracy |
| Gated Anti-Forgetting (Stage 5) | Full fine-tuning (35.2K) vs. zero-replay gate (+512 params, 0 old examples) vs. self-learned gate (+512 params) | New / Old rule OOD (3-seed mean): Full `57.5% / 17.9%`; Zero-replay gate **`99.67% / 100.00%`**; Learned gate **`100.00% / 100.00%`** |

### 3.2 Backbone Sycophancy Diagnostics & Pure-Base Circuit Fine-Tuning (`v2.0 → v4.5` · Qualitative Diagnostic Probes)
> **Methodological Note**: This phase is designed for mechanistic diagnosis rather than general LLM leaderboard scoring. The 10 blind probes and 8-turn stress test have small sample sizes and should be treated as a **Diagnostic Probe Suite**, not a statistical generalization benchmark.

- **`v2.0 → v2.5` (Custom 950K Chinese Core)**: Adding FiLM + MLP dual gating raised persona-surgery switching on ambiguous neutral sentences from `19.4%` to `100.0%`, with dynamic emotional inertia $\alpha$ separating ambiguous prompts (`0.634`) from explicit sarcasm (`0.071`). However, constrained by a 684-character vocabulary and zero pretraining, open-ended literal Chinese generalization was only `37.5%`.
- **`v3.0 → v3.5` (Instruct Backbone Audit)**: Bare `Qwen2.5-1.5B-Instruct` exhibited sycophantic self-contradiction under arithmetic pressure (*"Yes, your calculation is right. 17×6=102, not 112"*), and an external 338K white-box deliberation wrapper still left residual sycophantic prefixes; yet on competition sarcasm probes, the layer-19 external router detected sarcasm that fooled the bare 1.5B model.
- **`v4.5` (Qwen2.5-1.5B Pure Base · Free Colab T4)**: Fine-tuned full 28-layer LoRA (`r=16`) plus top-8-layer 4-persona MLP circuit gates (51.8 MB adapter weights) on 1,895 zero-cliché examples. All 10 blind diagnostic probes eliminated RLHF clichés and sycophantic splits; 71,680-dim MLP gates had strictly negative cosine similarity across all 6 persona pairs (`[-0.055, -0.010]`) with zero Top-12 neuron overlap; post-training layer-19 router recalibration restored 10/10.
- **Candid Failure Disclosure (8-Turn OOD Stress Test)**: Maintained 0 sycophantic splits across all 8 turns, but degraded noticeably on out-of-distribution prompts outside the training corpus (5/8 acceptable, 3/8 failures), including neologisms, second-step arithmetic distraction, and pseudo-terminology under philosophical questioning — demonstrating how narrow-template SFT compresses base-model expressive breadth.

### 3.3 Zero-LLM Continuous Homeostatic Survival & Capacity-Matched Controls (`v5.0` · 5 Seeds × 3,600 Ticks)
In a 9×9 continuously draining (`-1.4/tick`) grid world, an unseen purple star appears at tick 800, all food/poison laws invert without notice at tick 1,201, and original laws return unannounced at tick 2,401. To eliminate parameter-count confounding, this release includes **capacity-matched and larger** ungated baselines:

| Condition (All Zero-LLM / Zero-SFT) | Params (Total / Trainable) | Deaths over 3,600 Ticks (Mean ± SD) | Season A Return Deaths | Return First-150 Poisonings | Overall Foraging Precision | Exact Perm. $p$ vs. Ours (Deaths) |
|---|---:|---:|---:|---:|---:|---:|
| **`active_circuit` (Ours)** | 2,892 / 1,548 | **0.4 ± 0.8** (4/5 seeds: 0 deaths) | **0.0 ± 0.0** | **5.4 ± 2.7** | **98.7%** | — |
| `ensemble_no_gate` (same arch, ungated) | 3,135 / 711 | 78.2 ± 11.8 | 22.0 ± 5.1 | 0.8* | 88.1% | **$p = 0.00794$** |
| `naive_mlp_matched` (shared MLP, matched) | 2,897 / 2,897 | 31.0 ± 5.3 | 14.2 ± 3.1 | 22.0 ± 5.7 | 93.7% | **$p = 0.00794$** |
| `random` (random baseline) | 0 | 92.0 ± 5.4 | 28.4 ± 3.1 | 14.6 ± 2.4 | 51.3% | **$p = 0.00794$** |

> *Note: `ensemble_no_gate` logs only 0.8 poisonings in the first 150 return ticks not because it performs better, but because post-oscillation weight collapse drives pessimistic predictions and starvation avoidance (22.0 deaths in that phase). On Seed 42, encountering the unseen purple star amplifies ensemble uncertainty by 2.98×, flipping Expected Free Energy from `+20.16` (curious exploration at energy 80) to `-30.23` (risk aversion at energy 25).

### 3.4 Delayed-Gratification 2-Step Thought Chains, Bit-Exact Isolation & Signal Grounding (`v5.5` · 5 Seeds × 3,600 Ticks)
Harvesting a catalyst crystal incurs an immediate **`-6.0`** metabolic cost to switch internal bodily state before unlocking a matching vault for **`+52.0`** (mismatch shock `-24.0`), with lock-key pairings inverting unannounced across seasons. Visually identical Mystery Boxes yield `+44` or `-24` conditioned on raw external symbols (`SIG_PING` / `SIG_WARN`). All neural conditions are strictly matched at **3,672 parameters**:

| Condition (All 3,672 Params / Zero-LLM) | Total Deaths (3,600 Ticks) | Season A Return Deaths | Total Unlocks (Precision) | Return First-150 Unlocks / Shocks | Mystery-Box Signal Acc. | Exact Perm. $p$ (Deaths / Return Unlocks) |
|---|---:|---:|---:|---:|---:|---:|
| **`mental_chain_circuit` (Ours)** | **6.0 ± 2.0** | **0.0 ± 0.0** (5/5 zero deaths) | **405.2 (95.8%)** | **16.8 / 1.4** | **88.7%** (5/5 probes) | — |
| `one_step_circuit` (no 2-step rollout) | 29.0 ± 3.0 | 9.6 ± 2.9 | 56.2 (69.6%) | 1.0 / 0.8 | 89.3% | **$0.00794$ / $0.00794$** |
| `naive_chain_mlp` (no circuit gating) | 23.2 ± 7.0 | 12.2 ± 5.2 | 262.8 (88.5%) | 1.4 / 6.0 | 87.6% | **$0.00794$ / $0.00794$** |
| `random` (random baseline, 0 params) | 110.2 ± 8.8 | 36.2 ± 3.9 | 15.0 (15.3%) | 0.4 / 3.6 | 51.7% | **$0.00794$ / $0.00794$** |

- **Signal Grounding Probe**: At tick 3,590 on unseen combinations, all 5 seeds converge the predicted metabolic gap between `SIG_PING` and `SIG_WARN` to **`67.93 ± 0.22`** (true physical gap `68.00`, 0.1% error).
- **Optimizer Momentum-Leak Fix**: Unit testing uncovered that residual first-moment buffers (`exp_avg`) in a shared `Adam` optimizer still caused `0.18` weight drift on zero-gradient frozen slices. Strictly preserving inactive slices inside [`_train_step`](src/v5/multistep_creature.py) reduced cross-regime drift to `< 1e-5` with exact `0.0000` gate cosine similarity.

### 3.5 Dual-Organism Asymmetric Perception & Zero-Dictionary Emergent Communication (`v6.0` · 5 Seeds × 2,400 Ticks)
Two isomorphic **1,680-parameter** organisms (`A0`, `A1`) share a 9×9 grid where each can see only the hidden polarity of its *partner's* high-energy blind pods (`+48 / -38`). Each trains a 2-symbol neural vocal organ with zero predefined vocabulary via permutation-symmetric marginal-entropy regularization plus partner metabolic empathy feedback:

| Condition (1,680 Params / Agent) | Combined Deaths (2,400 Ticks) | Return-Phase Deaths | Blind-Pod Precision | Return First-150 (Safe / Poison) | Mean Channel MI | Exact Perm. $p$ (Deaths / Pod / Return Poison) |
|---|---:|---:|---:|---:|---:|---:|
| **`emergent_comms_circuit` (Ours)** | **11.2 ± 8.6** | **3.2 ± 4.9** | **88.2%** | **48.6 / 2.6** | 0.364 bits | — |
| `muted_solo_circuit` (muted ablation) | 35.8 ± 4.6 | 11.4 ± 3.2 | 43.7% | 35.4 / 2.0 | 0.000 bits | **$0.00794$ / $0.00794$** / $0.444$ |
| `emergent_comms_no_gate` (no gating) | 35.8 ± 11.2 | 14.4 ± 2.6 | 79.7% | 32.8 / 34.8 | 0.491 bits | **$0.01587$** / $0.0873$ / **$0.00794$** |

- **Spontaneous Dialect Symmetry Breaking & Bilingual Circuits**: On Seed 43, the two channels spontaneously evolve opposite dialects within the same world (`A0→A1: Sym0=Safe`, `A1→A0: Sym1=Safe`, pod precision `90.8%`). On Seed 42, agents adopt `Sym0=Safe` in Season A (`Regime 0`), spontaneously invent the inverted dialect `Sym1=Safe` in Season B (`Regime 1`), and recall `Regime 0` upon Season A return with 0 return-phase deaths.
- **Failure Seed & High-Variance Disclosure**: While Seeds 42/43/46 achieve very low deaths (`2, 7, 4`), **Seed 45 experienced single-channel collapse** (23 combined deaths, 0% return-phase pod accuracy) and Seed 46 also showed `A1→A0` single-channel collapse. Overall blind-pod precision between `emergent_comms_circuit` and `emergent_comms_no_gate` does not reach $p < 0.05$ (`p = 0.0873`); the statistically significant gains lie in survival deaths (`p = 0.01587`) and return-phase anti-forgetting poisonings (`2.6 vs. 34.8`, `p = 0.00794`).

---

## 4. Limitations & Scope Boundaries

1. **Low-Dimensional Environments**: `v5.0–v6.0` operate in 9×9 symbolic grids with 2-symbol discrete channels and do not yet test high-dimensional visual perception or compositional syntax.
2. **Small LLM Diagnostic Samples**: The `v3.5–v4.5` dialogue evaluations are small-sample qualitative probes rather than large-scale standard benchmarks (e.g., MMLU, GSM8K, TruthfulQA).
3. **Browser Sandboxes vs. PyTorch Models**: The three HTML5 interactive sandboxes under [docs/demos/](docs/demos/) run lightweight client-side JavaScript approximations for smooth zero-backend execution; all quantitative tables and $p$-values come strictly from the PyTorch implementations in `src/`.
4. **Large Weights Excluded from Git**: The 51.8 MB `v4.5` adapter weights are not committed directly; reproduce them in one click on a free Google Colab T4 using [notebooks/TinyThinkLab_v4_Colab_T4.ipynb](notebooks/TinyThinkLab_v4_Colab_T4.ipynb).

---

## 5. Repository Layout & Reproduction Guide

```text
TinyThinkLab/
├── .github/workflows/ci.yml                # Automated CPU GitHub Actions CI (36 pytest unit tests)
├── docs/
│   ├── index.html                          # Bilingual GitHub Pages portal for sandboxes & report
│   ├── TinyThinkLab_Technical_Report.pdf   # Formal technical report (derivations, 5-seed stats & failures)
│   └── demos/                              # Bilingual v5.0 / v5.5 / v6.0 standalone HTML5 sandboxes
├── experiments/                            # Raw JSON experiment logs (per-seed traces & exact p-values)
├── notebooks/
│   └── TinyThinkLab_v4_Colab_T4.ipynb      # v4.5 Qwen2.5-1.5B Pure-Base free Colab T4 notebook
├── scripts/
│   └── generate_pdf_report.py              # Technical report PDF generator
├── src/
│   ├── models/  interp/  train/            # v1.0 looped reasoning, head ablation, patching & +512 gate
│   ├── v2/  v25/                           # v2.0–v2.5 custom Chinese persona & FiLM+MLP inertia core
│   ├── v3/  v35/  v4/                      # v3.0–v4.5 backbone audit, clean corpus & circuit-gated base
│   ├── v5/                                 # v5.0 homeostatic creature & v5.5 delayed-gratification chain
│   ├── v6/                                 # v6.0 asymmetric dual-agent world & emergent vocal organ
│   └── utils/stats_utils.py                # Exact Fisher–Pitman permutation & Mann–Whitney U tests
└── tests/                                  # 36 end-to-end & mechanistic unit tests
```

### Quick Reproduction (CPU Only)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all 36 unit tests (covering v1.0 → v6.0 mechanisms & bit-exact zero-momentum-leakage checks)
pytest -q tests/

# 2. Reproduce v1.0 looped latent reasoning & zero-forgetting circuit gating
python -m src.train.stage2_train
python -m src.interp.circuit_analyzer
python -m src.train.stage5_circuit_gate

# 3. Reproduce v5.0 / v5.5 / v6.0 5-seed benchmarks & exact permutation tests
PYTHONPATH=. python src/v5/run_v5_life_experiment.py
PYTHONPATH=. python src/v5/run_v5_5_chain_experiment.py
PYTHONPATH=. python src/v6/run_v6_social_experiment.py
```

---

## License

Released under the [MIT License](LICENSE).
