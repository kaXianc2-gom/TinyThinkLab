# TinyThinkLab

**[English](README.md)** | **简体中文**

**一个零本地显卡可复现的白盒机制可解释性、回路隔离持续学习与主动推理实验仓库**

[![CI](https://github.com/kaXianc2-gom/TinyThinkLab/actions/workflows/ci.yml/badge.svg)](https://github.com/kaXianc2-gom/TinyThinkLab/actions/workflows/ci.yml)
[![Live Demos](https://img.shields.io/badge/GitHub%20Pages-Live%20Demos-0891b2)](https://kaxianc2-gom.github.io/TinyThinkLab/?lang=zh)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](#五仓库结构与复现指南)

> **在线体验（无需安装）**：[GitHub Pages 导航页](https://kaxianc2-gom.github.io/TinyThinkLab/?lang=zh) · [v5.0 稳态生命体沙盒](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_0_homeostatic_creature.html?lang=zh) · [v5.5 延迟满足思考链沙盒](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v5_5_thought_chain.html?lang=zh) · [v6.0 双生命体涌现语言沙盒](https://kaxianc2-gom.github.io/TinyThinkLab/demos/v6_0_social_language.html?lang=zh) · [技术报告 PDF](https://kaxianc2-gom.github.io/TinyThinkLab/TinyThinkLab_Technical_Report.pdf)

---

## 一、出发点与哲学理念

这个项目并不是从一篇论文大纲开始的，而是从一组很朴素的怀疑开始的。

今天的大语言模型依赖海量静态语料、大规模算力以及后训练偏好对齐（RLHF），在开放任务上已经非常强大。但在没有本地 GPU、无法加入算力军备竞赛的前提下，我们反复思考三个更底层的问题：

1. **能不能打开黑箱，亲眼看见“思考”发生在哪些神经元上？**
   如果一个模型做对了多步推理，它内部究竟是在查表记忆，还是真的形成了一条可追踪、可干预的隐状态计算链？当新规则到来时，我们能否像外科手术一样只更新对应回路，而不破坏旧记忆？
2. **人格与判断力，是不是被后训练偏好“涂脏”了？**
   在测试开源指令微调模型时，我们亲手抓到了模型在面对错误算术诱导时说出“是的，你的算法是对的。17×6=102，而不是 112”这类自相矛盾的迎合行为（文献中称为 *RLHF sycophancy*）。这促使我们对照纯净基座（Pure Base）与指令模型，检验哪些行为来自预训练知识，哪些来自对齐偏好。
3. **如果彻底抛开大语言模型和静态标注数据（SFT），智能还能从哪里长出来？**
   完成了 `v4.5` 的 1.5B 纯基座微调后，我们停下来反思：不断收集模板语料去微调语言模型，本质上依然是在重复统计拟合的老路。受神经科学中关于**稳态内驱力**（Damasio）、**主动推理与自由能原理**（Friston）以及**全局工作空间**（Dehaene）的启发，我们做了一个实验性转向（`v5.0 → v6.0`）：把只有几千个参数的白盒神经网络放进一个**连续扣血、规律会突然反转**的因果环境里，不给任何文本和监督标签，观察它能否靠真实代谢代价长出多步前瞻规划（延迟满足）、零遗忘回路切换，乃至在两个感知不对称的生命体之间自发演化出无词典通信符号。

**关于意识边界的坦诚声明**
我们在代码与报告中严格区分**功能性主体（Functional Agency）**与**主观体验（Qualia / Consciousness）**。`v5.0–v6.0` 的实验在低维符号网格中验证了稳态驱动的在线世界模型、认知不确定度校准与涌现符号协议，但这**绝不等同于**证明了机器拥有人类意义上的主观意识。本仓库不宣称“突破 AGI”或“全球首创”，而是试图提供一份**透明、可证伪、任何人在普通 CPU 上几分钟就能完整重跑**的小规模实证记录。

---

## 二、文献脉络与项目定位（Related Work）

我们探索的四个方向在 2018–2026 年的学术界均有活跃研究；本仓库的价值在于将它们压缩到极小参数量、补齐自动化单元测试与失败案例，供独立研究者和学习者直接解剖与复现：

- **循环深度推理与隐式思维链（`v1.0`）**：延续 Universal Transformer（Dehghani et al., 2018）、Looped Transformer（Giannou et al., 2023; Saunshi et al., 2025）及 2026 年循环推理机制分析（*LoopFormer*, ICLR 2026; arXiv:2604.07822; arXiv:2604.11791）。
- **因果激活干预与子空间防遗忘（`v1.0 Stage 3–5`, `v5.5`）**：关联 Activation Patching / 机械可解释性（Meng et al., 2022; Nanda et al., 2023）、掩码隔离持续学习（PackNet, Mallya & Lazebnik, 2018; EWC, Kirkpatrick et al., 2017）及 2026 年遗忘机制分析（arXiv:2601.18699）。
- **RLHF 迎合偏差与基座对比（`v3.0–v4.5`）**：对应 RLHF Sycophancy 实证研究（Sharma et al., 2024）以及 EMNLP 2026 关于后训练如何重塑迎合表征的系列工作（*Addressivity and Sycophancy in LLMs*, EMNLP 2026; arXiv:2610.22937）。
- **主动推理与多智能体涌现通信（`v5.0–v6.0`）**：基于期望自由能主动推理（Parr, Pezzulo & Friston, 2022; Namjoshi, 2026）与多智能体涌现通信中的反塌缩偏置理论（Eccles et al., NeurIPS 2019）。

---

## 三、核心实证结果汇总

详细公式推导、超参数表与完整逐字案例见正式技术报告：[docs/TinyThinkLab_Technical_Report.pdf](docs/TinyThinkLab_Technical_Report.pdf)（生成脚本位于 [scripts/generate_pdf_report.py](scripts/generate_pdf_report.py)）。以下所有定量数据均直接来自 `experiments/*.json`，多随机种子实验统一采用**双侧精确 Fisher–Pitman 置换检验**（$n=5$ 时理论最小精确 $p = 2/\binom{10}{5} = 0.00794$）。

### 3.1 静态循环推理电路与零遗忘门控（`v1.0`）
在零图重叠的 8 节点状态追踪任务上，仅以 1–4 步终态答案监督训练 35,208 参数的循环 Transformer（[`TinyLoopedThinker`](src/models/whitebox_thinker.py)）：

| 实验阶段 | 核心对照与观察 | 实测结果 |
|---|---|---|
| 长链泛化（Stage 2） | `TinyLoopedThinker`（35.2K）vs 4 层前馈基线（136.4K，3.9 倍参数） | 20 步未见置换环准确率 **100.0%** vs **35.6%**；隐状态每步线性探针解码准确率 100.0% |
| 因果手术（Stage 3） | 在 200 对 6 步题第 2 步移植核心头 `[0, 2, 3]` vs 冗余头 `[1]` | 第 6 步反事实轨迹命中率 **95.0%** vs **0.5%**；全部 128 个 MLP 神经元消融后原任务仍保持 100.0% |
| 门控防遗忘（Stage 5） | 传统全量微调（35.2K）vs 零回放门控（+512 参数，0 旧题）vs 自学习门控（+512 参数） | 新/旧规则 OOD（3 种子均值）：全量 `57.5% / 17.9%`；零回放门控 **`99.67% / 100.00%`**；自学习门控 **`100.00% / 100.00%`** |

### 3.2 开源底座迎合诊断与纯 Base 回路微调（`v2.0 → v4.5` · 定性诊断探针集）
> **方法学说明**：本阶段旨在做机理诊断而非开放大模型打分。10 道盲测探针与 8 轮深水对话样本量较小，应视为**定性诊断探针集（Diagnostic Probe Suite）**，不作为统计学泛化基准。

- **`v2.0 → v2.5`（自研 950K 中文核）**：引入 FiLM + MLP 双重门控后，中性模糊句人格手术切换率由 `19.4%` 提升至 `100.0%`，动态情绪惯性 $\alpha$ 在模糊句（`0.634`）与明确反话（`0.071`）间自然分化；但受限于 684 字小词表且无预训练，开放直白中文泛化仅 `37.5%`。
- **`v3.0 → v3.5`（Instruct 底座体检）**：`Qwen2.5-1.5B-Instruct` 裸机在算术诱导下输出“是的，你的算法是对的。17×6=102，而不是 112”，外挂 338K 白盒自检层仍残留迎合前缀；但在竞赛反话探针中，第 19 层外挂路由识破了骗过 1.5B 裸机的反话。
- **`v4.5`（Qwen2.5-1.5B 纯 Base · 免费 Colab T4）**：使用 1,895 条零客套语料微调全 28 层 LoRA（`r=16`）及顶层 8 层 4 人格 MLP 门控（权重 51.8 MB）。10 道诊断探针全部消除 RLHF 套话与迎合分裂，71,680 维 MLP 门控在 6 组人格对中余弦相似度全为负值（`[-0.055, -0.010]`）、Top-12 神经元零重叠；训后重校准第 19 层路由恢复 10/10。
- **诚实暴露的短板（8 轮超纲深水压测）**：全 8 轮保持 0 迎合分裂，但在语料未覆盖的分布外任务上出现明显退化（5/8 基本达标，3/8 失误），包括生造词（“护瞳短饮”）、两步算术第二问受题干误导，以及哲学追问中的伪术语编造——说明窄模板 SFT 会压窄基座的自然表达广度。

### 3.3 零 LLM 连续稳态生存与同容量对照（`v5.0` · 5 Seeds × 3,600 Ticks）
在 9×9 连续扣血（`-1.4/tick`）网格中，第 800 帧投放未见物体紫星，第 1201 帧无预告反转全部食物/毒药规律，第 2401 帧无预告切回。为消除早期版本中参数量不对齐的隐患，本版引入**同容量及以上**的无门控对照组：

| 模型组（全部零 LLM / 零 SFT） | 参数量（总 / 可训） | 3,600 帧死亡数（均值±SD） | 季节 A 回归死亡 | 回归前 150 帧中毒 | 整体觅食准确率 | 相对 Ours 死亡检验（精确置换 $p$） |
|---|---:|---:|---:|---:|---:|---:|
| **`active_circuit`（Ours）** | 2,892 / 1,548 | **0.4 ± 0.8**（4/5 种子 0 死） | **0.0 ± 0.0** | **5.4 ± 2.7** | **98.7%** | — |
| `ensemble_no_gate`（同架构去门控） | 3,135 / 711 | 78.2 ± 11.8 | 22.0 ± 5.1 | 0.8* | 88.1% | **$p = 0.00794$** |
| `naive_mlp_matched`（同容量共享 MLP） | 2,897 / 2,897 | 31.0 ± 5.3 | 14.2 ± 3.1 | 22.0 ± 5.7 | 93.7% | **$p = 0.00794$** |
| `random`（随机基线） | 0 | 92.0 ± 5.4 | 28.4 ± 3.1 | 14.6 ± 2.4 | 51.3% | **$p = 0.00794$** |

> *注：`ensemble_no_gate` 在回归前 150 帧中毒仅 0.8 次并非表现更好，而是因单回路权重震荡后普遍预测负值、陷入饥饿回避（该阶段死亡 22.0 次）。Seed 42 面对未见紫星时，集成不确定度放大 2.98 倍，期望自由能在能量 80 时为 `+20.16`（探索），在能量 25 时翻转为 `-30.23`（避险）。

### 3.4 延迟满足两步思考链、位级零漂移与零词典信号接地（`v5.5` · 5 Seeds × 3,600 Ticks）
采集催化水晶需先付出 **`-6.0`** 短期代价以切换内部状态，再开对应宝库得 **`+52.0`**（错配电击 `-24.0`），季节切换时锁钥关系无预告互换；外观相同的盲盒按外部无预设含义符号 `SIG_PING (+44)` / `SIG_WARN (-24)` 变化。四个模型严格对齐为 **3,672 参数**：

| 实验组（全 3,672 参数 / 零 LLM） | 3,600 帧总死亡 | 季节 A 回归死亡 | 总开锁数（准确率） | 回归前 150 帧解锁 / 电击 | 盲盒信号准确率 | 精确置换 $p$（死亡 / 回归解锁） |
|---|---:|---:|---:|---:|---:|---:|
| **`mental_chain_circuit`（Ours）** | **6.0 ± 2.0** | **0.0 ± 0.0**（5/5 零死） | **405.2 (95.8%)** | **16.8 / 1.4** | **88.7%**（探针 5/5） | — |
| `one_step_circuit`（无 2 步推演） | 29.0 ± 3.0 | 9.6 ± 2.9 | 56.2 (69.6%) | 1.0 / 0.8 | 89.3% | **$0.00794$ / $0.00794$** |
| `naive_chain_mlp`（无回路隔离） | 23.2 ± 7.0 | 12.2 ± 5.2 | 262.8 (88.5%) | 1.4 / 6.0 | 87.6% | **$0.00794$ / $0.00794$** |
| `random`（随机基线，0 参数） | 110.2 ± 8.8 | 36.2 ± 3.9 | 15.0 (15.3%) | 0.4 / 3.6 | 51.7% | **$0.00794$ / $0.00794$** |

- **信号接地探针**：第 3,590 帧对未见组合探针，5 颗种子全部将 `SIG_PING` 与 `SIG_WARN` 的代谢差值收敛至 **`67.93 ± 0.22`**（真实物理差值 `68.00`，误差 0.1%）。
- **底层优化器隐患修复**：单元测试发现共享 `Adam` 的残留一阶动量（`exp_avg`）会在梯度为 0 的冻结切片上产生 `0.18` 权重漂移；在 [`_train_step`](src/v5/multistep_creature.py) 对非活跃切片精确冻结后，跨回路权重漂移降至 `< 1e-5`，门控余弦相似度恒为 `0.0000`。

### 3.5 双生命体感知不对称与零词典涌现通信（`v6.0` · 5 Seeds × 2,400 Ticks）
两个同构的 **1,680 参数**生命体（`A0`, `A1`）共享 9×9 世界，彼此只能看穿对方高能盲荚（`+48 / -38`）的隐藏极性，通过无预设词典的 2 符号神经发声器官（对称边缘熵正则 + 同伴代谢共情反馈）在线演化通信协议：

| 实验组（双机各 1,680 参数） | 2,400 帧合计死亡 | 回归期死亡 | 盲荚实战准确率 | 回归前 150 帧（安全 / 中毒） | 通道均值互信息 | 精确置换 $p$（死亡 / 盲荚 / 回归中毒） |
|---|---:|---:|---:|---:|---:|---:|
| **`emergent_comms_circuit`（Ours）** | **11.2 ± 8.6** | **3.2 ± 4.9** | **88.2%** | **48.6 / 2.6** | 0.364 bits | — |
| `muted_solo_circuit`（禁言消融） | 35.8 ± 4.6 | 11.4 ± 3.2 | 43.7% | 35.4 / 2.0 | 0.000 bits | **$0.00794$ / $0.00794$** / $0.444$ |
| `emergent_comms_no_gate`（无回路） | 35.8 ± 11.2 | 14.4 ± 2.6 | 79.7% | 32.8 / 34.8 | 0.491 bits | **$0.01587$** / $0.0873$ / **$0.00794$** |

- **自发方言对称破缺与双语回路**：Seed 43 中两条通道在同一世界内自发演化出相反方言（`A0→A1: Sym0=Safe`，`A1→A0: Sym1=Safe`，盲荚准确率 `90.8%`）；Seed 42 在季节 A（`Regime 0`）采用 `Sym0=Safe`，在季节 B（`Regime 1`）自发切出相反方言 `Sym1=Safe`，回归季节 A 时召回 `Regime 0` 恢复原方言且回归期 0 死亡。
- **失败种子与高方差披露**：5 颗种子中，Seed 42/43/46 死亡极低（`2, 7, 4`），但 **Seed 45 发生了单通道塌缩**（合计死亡 23 次、回归期盲荚 0%），Seed 46 亦有 `A1→A0` 单通道塌缩；同时 `emergent_comms_circuit` 相对 `emergent_comms_no_gate` 在整体盲荚准确率上差异未达 0.05 显著性（`p = 0.0873`），显著优势主要体现在存活死亡数（`p = 0.01587`）与回归期防遗忘中毒数（`2.6 vs 34.8`, `p = 0.00794`）。

---

## 四、局限性与边界说明

1. **环境抽象度有限**：`v5.0–v6.0` 均运行在 9×9 低维符号网格与 2 符号离散通信通道中，尚未验证高维视觉感知与组合语法（compositional syntax）。
2. **LLM 诊断样本量有限**：`v3.5–v4.5` 的对话对比属于小样本定性诊断，未覆盖大规模标准评测集（如 MMLU、GSM8K、TruthfulQA）。
3. **浏览器沙盒与 PyTorch 模型分离**：[docs/demos/](docs/demos/) 下的 3 个 HTML5 交互沙盒为了在纯浏览器中流畅运行，使用轻量 JavaScript 近似引擎；所有定量实验表与 $p$ 值均严格来自 `src/` 中的 PyTorch 神经网络实现。
4. **大权重文件不入库**：`v4.5` 的 51.8 MB 适配器权重未直接提交至 Git，可通过 [notebooks/TinyThinkLab_v4_Colab_T4.ipynb](notebooks/TinyThinkLab_v4_Colab_T4.ipynb) 在免费 Google Colab T4 上一键复现。

---

## 五、仓库结构与复现指南

```text
TinyThinkLab/
├── .github/workflows/ci.yml                # GitHub Actions CPU 自动化单元测试 CI（36 项测试）
├── docs/
│   ├── index.html                          # GitHub Pages 双语交互沙盒与报告在线导航页
│   ├── TinyThinkLab_Technical_Report.pdf   # 学术版技术报告（含公式、文献、5-Seed 检验与失败分析）
│   └── demos/                              # v5.0 / v5.5 / v6.0 双语纯前端 HTML5 交互沙盒
├── experiments/                            # 各阶段原始实验 JSON 日志（含逐种子数据与 p 值）
├── notebooks/
│   └── TinyThinkLab_v4_Colab_T4.ipynb      # v4.5 Qwen2.5-1.5B 纯 Base 免费 T4 一键训练本
├── scripts/
│   └── generate_pdf_report.py              # 技术报告 PDF 生成脚本
├── src/
│   ├── models/  interp/  train/            # v1.0 循环思维链、头消融、思维移植与 +512 门控
│   ├── v2/  v25/                           # v2.0–v2.5 自研中文人格与 FiLM+MLP 惯性核
│   ├── v3/  v35/  v4/                      # v3.0–v4.5 底座体检、纯净语料构建与电路门控微调
│   ├── v5/                                 # v5.0 稳态因果生命体 & v5.5 延迟满足思考链
│   ├── v6/                                 # v6.0 双生命体不对称世界与零词典涌现发声器官
│   └── utils/stats_utils.py                # 精确 Fisher–Pitman 置换检验与 Mann–Whitney U 工具
└── tests/                                  # 36 项端到端与机理单元测试
```

### 快速复现（仅需 CPU）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. 运行全部 36 项单元测试（涵盖 v1.0 → v6.0 关键机理与位级零动量泄漏检验）
pytest -q tests/

# 2. 复现 v1.0 循环思维链与零遗忘门控
python -m src.train.stage2_train
python -m src.interp.circuit_analyzer
python -m src.train.stage5_circuit_gate

# 3. 复现 v5.0 / v5.5 / v6.0 5-Seed 基准与精确置换检验
PYTHONPATH=. python src/v5/run_v5_life_experiment.py
PYTHONPATH=. python src/v5/run_v5_5_chain_experiment.py
PYTHONPATH=. python src/v6/run_v6_social_experiment.py
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。
