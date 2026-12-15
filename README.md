# TinyThinkLab

一个完全从零搭建、白盒透明的微型「循环思考 + 电路发现 + 电路引导微调 + 电路门控」实验框架。

## 核心成果总览（全部实测数据，零规则图重叠）

| 阶段 | 核心实验 | 关键实测结论 |
| :--- | :--- | :--- |
| **阶段 1** | 白盒循环模型 [`TinyLoopedThinker`](src/models/whitebox_thinker.py) | 仅 **35,208 参数 (~140 KB)**，手写逐头注意力与逐神经元 MLP，内置消融/修补钩子 |
| **阶段 2** | 长度泛化对照（仅训 1~4 步最终答案） | 20 步未见置换图：**35K 循环模型 100.0%** vs **136K 四层非循环基线 35.6%**；未监督中间思考轨迹 100.0% 吻合 |
| **阶段 3** | 白盒电路解剖与思维移植 | 发现核心查表头 `[0, 2, 3]`（Head 0 寻址 **97.6%**）、冗余备份头 `Head 1`、**128 MLP 神经元 100% 沉睡**；第 2 步核心头移植反事实命中率 **95.0%**（对照仅 0.5%） |
| **阶段 4** | 电路引导微调（3 种子均值） | 160 题极少样本 `SHIFTED` OOD：**电路引导 99.6%** vs 全量微调 77.7% vs 随机掩码 56.8%；术后验证 `Head 1` 自动转岗读 `[MODE]`（4.4%→37.5%），关 MLP 旧能力瞬间复活 +67.0% |
| **阶段 5** | 512 参数电路门控 [`CircuitGatedThinker`](src/train/stage5_circuit_gate.py) | 总计 **35,720 参数 (~143 KB)**：零回放旧题下新/旧 OOD **99.67% / 100.00%**；自学习门控下新/旧 OOD **100.00% / 100.00%**（20 步压测 **99.89% / 100.00%**） |

## 目录结构

```text
tiny_think_lab/
├── src/
│   ├── tasks/pointer_chasing.py     # 反死记硬背的多步符号状态追踪任务（3 种规则模式）
│   ├── models/whitebox_thinker.py   # 手写白盒循环思考模型 + 因果干预钩子 + 非循环基线
│   ├── interp/circuit_analyzer.py   # 注意力头分工、16 子集穷举、MLP 归因与思维移植引擎
│   └── train/
│       ├── stage2_train.py          # 阶段 2：三模型对比训练与未监督思考轨迹评测
│       ├── stage4_circuit_ft.py     # 阶段 4：四策略电路引导微调与术后二次解剖
│       └── stage5_circuit_gate.py   # 阶段 5：512 参数电路门控与零遗忘双规则验证
├── tests/                           # 12 项全量自动化单元测试
├── experiments/                     # 阶段 2–5 完整实验 JSON 记录
└── checkpoints/                     # 已训练模型权重快照
```

## 一键复现命令

```bash
# 1. 运行全量 12 项自动化单元测试
.venv/bin/pytest -q tests/

# 2. 依次复现阶段 2 -> 阶段 3 -> 阶段 4 -> 阶段 5
.venv/bin/python -m src.train.stage2_train
.venv/bin/python -m src.interp.circuit_analyzer
.venv/bin/python -m src.train.stage4_circuit_ft
.venv/bin/python -m src.train.stage5_circuit_gate
```
