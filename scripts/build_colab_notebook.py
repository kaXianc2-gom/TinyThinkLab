"""Generate a completely self-contained, 1-click Google Colab T4 GPU Notebook for TinyThinkLab v4.5.

Embeds:
- `src/v4/clean_dataset.py` (hand-crafted gold core + 10 strictly disjoint blind probes)
- `src/v4/corpus_builder.py` (1,895-sample zero-RLHF, anti-sycophancy Chinese CoT generator)
- CUDA mixed-precision (`fp16` / `bf16`) `CircuitGatedBaseBrain` (Full-Layer LoRA + Upper-8-Layer
  4-Persona MLP Circuit Gates + White-Box Autonomous Persona Router)
- Automatic 10-probe zero-wrapper blind evaluation, interactive chat cell, and dual backup
  to Google Drive + direct browser download.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_REPO = ROOT / "notebooks" / "TinyThinkLab_v4_Colab_T4.ipynb"
OUT_DESKTOP = Path("/home/antigravity/Desktop/TinyThinkLab_v4_Colab_T4.ipynb")
OUT_ARTIFACT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "01f07f2a-625e-452e-8193-cf30410984a1/TinyThinkLab_v4_Colab_T4.ipynb"
)


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def build_notebook() -> dict:
    clean_ds_src = (ROOT / "src/v4/clean_dataset.py").read_text(encoding="utf-8")
    corpus_builder_src = (ROOT / "src/v4/corpus_builder.py").read_text(encoding="utf-8")

    # Adjust relative import inside corpus_builder for flat Colab folder
    corpus_builder_colab = corpus_builder_src.replace(
        "from src.v4.clean_dataset import (",
        "from clean_dataset import (",
    )

    cell_intro = _md_cell("""
# 🧠 TinyThinkLab v4.5 · 纯净零 RLHF `Base` 底座 + 白盒电路门控一键训练本（Google Colab 免费 T4 专版）

### 使用只需 3 步（全程无需本地显卡、无需写代码）
1. **打开免费显卡**：点击顶部菜单 **`代码执行程序 (Runtime)` → `更改运行时类型 (Change runtime type)` → 硬件加速器选 `T4 GPU` → `保存`**；
2. **一键开跑**：点击顶部菜单 **`代码执行程序 (Runtime)` → `全部运行 (Run all)`**；
3. **带走专属模型**：大约 **15–22 分钟**训练并自动完成 10 道严酷盲测后，最后一格会自动把几十 MB 的专属权重保存到你的 Google Drive 并弹出浏览器下载！

### 本训练本核心亮点
- **彻底告别脏底座与人格分裂**：直接使用零 RLHF 客服私货的纯净 `Qwen/Qwen2.5-1.5B`（或 `3B`）**`Base`** 底座；
- **1,895 条纯净反迎合思辨语料**：内嵌高中数理化推导、逆否逻辑、反迎合算术纠错、反话共情、冷静立界、跨轮心情惯性与按需记忆，自动质检确保 **0 条 RLHF 套话、0 条盲测题泄露**；
- **白盒双引擎微调**：第 `2/3` 层自主情绪/惯性路由 + 全层共享推理 LoRA + 顶层 8 层 **4 人格专属 MLP 神经元电路门控**（`v1.0` 零遗忘核心技术扩展到十亿级中文模型）。
""")

    cell_setup = _code_cell("""
#@title 1️⃣ 检查免费 GPU 显卡 & 配置训练参数（直接运行即可）
MODEL_ID = "Qwen/Qwen2.5-1.5B" #@param ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-0.5B"]
EPOCHS = 3 #@param {type:"integer"}
LORA_RANK = 16 #@param [8, 16, 32]
GATE_STRENGTH = 0.15 #@param {type:"number"}
LEARNING_RATE = 2e-4 #@param {type:"number"}
SAVE_TO_GOOGLE_DRIVE = True #@param {type:"boolean"}

import os, sys, time, subprocess
import torch

print("PyTorch:", torch.__version__)
if not torch.cuda.is_available():
    raise RuntimeError(
        "❌ 未检测到 GPU！请点击顶部菜单：代码执行程序 (Runtime) -> 更改运行时类型 -> 选择 T4 GPU -> 保存后再重新运行。"
    )

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"✅ 已连接免费显卡: {gpu_name} ({vram_gb:.1f} GB VRAM)")

# Ensure up-to-date transformers & accelerate
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.46.0", "accelerate"])

WORK_DIR = "/content/tinythinklab_v4"
os.makedirs(WORK_DIR, exist_ok=True)
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)
print(f"✅ 工作目录就绪: {WORK_DIR} | 目标纯净 Base 底座: {MODEL_ID}")
""")

    cell_corpus = _code_cell(
        "#@title 2️⃣ 生成并质检 1,895 条零私货反迎合思辨语料（自动校验 0 套话、0 盲测泄露）\n"
        "from pathlib import Path\n"
        "import json\n\n"
        f"CLEAN_DATASET_CODE = {clean_ds_src!r}\n"
        f"CORPUS_BUILDER_CODE = {corpus_builder_colab!r}\n\n"
        "Path('/content/tinythinklab_v4/clean_dataset.py').write_text(CLEAN_DATASET_CODE, encoding='utf-8')\n"
        "Path('/content/tinythinklab_v4/corpus_builder.py').write_text(CORPUS_BUILDER_CODE, encoding='utf-8')\n\n"
        "from clean_dataset import BLIND_EVAL_PROBES, PERSONA_NAMES, PERSONA_TO_ID, build_prompt_only, parse_structured_output\n"
        "from corpus_builder import build_clean_corpus_2k, export_jsonl\n\n"
        "corpus_examples = build_clean_corpus_2k(seed=2026)\n"
        "corpus_stats = export_jsonl(Path('/content/tinythinklab_v4/v4_clean_corpus_2k.jsonl'), seed=2026)\n"
        "print('✅ 纯净语料生成并质检通过:')\n"
        "print(json.dumps(corpus_stats, ensure_ascii=False, indent=2))\n"
    )

    cell_arch = _code_cell("""
#@title 3️⃣ 构建 CUDA 加速版 v4 白盒电路门控大脑（全层 LoRA + 顶层 8 层 4 人格 MLP 门控 + 白盒路由）
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

class WhiteBoxPersonaGateRouter(nn.Module):
    def __init__(self, hidden_size: int, num_personas: int = 4, bottleneck: int = 192):
        super().__init__()
        self.register_buffer("hidden_mean", torch.zeros(hidden_size))
        self.net = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.persona_head = nn.Linear(bottleneck, num_personas)
        self.inertia_head = nn.Linear(bottleneck, 1)

    def normalize(self, h: torch.Tensor) -> torch.Tensor:
        centered = h - self.hidden_mean.to(h.device, h.dtype)
        return F.normalize(centered, dim=-1, eps=1e-6)

    def forward(self, h: torch.Tensor):
        z = self.net(self.normalize(h))
        return self.persona_head(z), torch.sigmoid(self.inertia_head(z)).squeeze(-1)

class LoRAAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16, lora_alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.scale = lora_alpha / float(rank)
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        out = self.lora_b(self.lora_a(self.dropout(x.float()))) * self.scale
        return out.to(orig_dtype)

class PersonaMLPCircuitGate(nn.Module):
    def __init__(self, num_personas: int, intermediate_size: int, gate_strength: float = 0.15):
        super().__init__()
        self.gate_strength = gate_strength
        self.gate_table = nn.Parameter(torch.zeros(num_personas, intermediate_size))

    def forward(self, neurons: torch.Tensor, persona_probs: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh(persona_probs.float() @ self.gate_table)
        scale = (1.0 + self.gate_strength * delta).unsqueeze(1).to(neurons.dtype)
        return neurons * scale

class ColabCircuitGatedBrain(nn.Module):
    def __init__(self, model_id: str, lora_rank: int = 16, gate_strength: float = 0.15):
        super().__init__()
        self.model_id = model_id
        self.lora_rank = lora_rank
        self.gate_strength = gate_strength
        self.device = torch.device("cuda")
        self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        print(f"⏳ 正在从 Hugging Face 拉取纯净 Base 底座: {model_id} (compute_dtype={self.amp_dtype}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=self.amp_dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        # Enable gradient checkpointing for >=3B models so T4 16GB never OOMs
        if sum(p.numel() for p in self.backbone.parameters()) >= 2_500_000_000:
            self.backbone.gradient_checkpointing_enable()
            self.backbone.enable_input_require_grads()
            print("✅ 已为 3B 底座开启 Gradient Checkpointing（T4 16GB 显存安全模式）")

        cfg = self.backbone.config
        self.num_layers = len(self.backbone.model.layers)
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        self.router_layer = round(self.num_layers * 2 / 3)
        self.gate_start_layer = max(0, self.num_layers - 8)

        self.router = WhiteBoxPersonaGateRouter(self.hidden_size, len(PERSONA_NAMES)).to(self.device)
        self.loras = nn.ModuleDict()
        self.persona_gates = nn.ModuleList()
        self._active_persona_probs = None
        self._hooks = []

        lora_targets = ["self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"]
        for idx, layer in enumerate(self.backbone.model.layers):
            for rel in lora_targets:
                parent_name, attr_name = rel.split(".")
                submod = getattr(getattr(layer, parent_name), attr_name)
                adp = LoRAAdapter(submod.in_features, submod.out_features, rank=lora_rank, lora_alpha=lora_rank * 2.0).to(self.device)
                self.loras[f"L{idx}_{parent_name}_{attr_name}"] = adp
                self._hooks.append(submod.register_forward_hook(self._make_lora_hook(adp)))

            if idx >= self.gate_start_layer:
                pg = PersonaMLPCircuitGate(len(PERSONA_NAMES), self.intermediate_size, gate_strength=gate_strength).to(self.device)
                self.persona_gates.append(pg)
                self._hooks.append(layer.mlp.down_proj.register_forward_pre_hook(self._make_gate_hook(pg)))

        self.reset_state()
        n_base = sum(p.numel() for p in self.backbone.parameters())
        n_lora = sum(p.numel() for p in self.loras.parameters())
        n_gate = sum(p.numel() for p in self.persona_gates.parameters())
        n_rtr = sum(p.numel() for p in self.router.parameters())
        print(
            f"✅ 架构构建完成 | 冻结纯净 Base={n_base:,} | 全层 LoRA={n_lora:,} | "
            f"顶层8层人格门控={n_gate:,} | 第{self.router_layer}层路由={n_rtr:,}"
        )

    def _make_lora_hook(self, adp):
        def _hook(_mod, inp, out):
            return out + adp(inp[0])
        return _hook

    def _make_gate_hook(self, pg):
        def _pre_hook(_mod, inp):
            if self._active_persona_probs is None:
                return inp
            return (pg(inp[0], self._active_persona_probs),) + inp[1:]
        return _pre_hook

    def reset_state(self):
        self.prev_persona_probs = torch.full((1, len(PERSONA_NAMES)), 0.25, device=self.device)
        self.prev_mood_name = "中性"
        self.trust = 0.65
        self.skepticism = 0.25
        self.memories = []

    @torch.no_grad()
    def encode_router_vector(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        self._active_persona_probs = None
        out = self.backbone.model(input_ids=ids, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[self.router_layer].float().mean(dim=1).squeeze(0)
        return h

    def add_memory(self, fact: str):
        self.memories.append((fact, self.encode_router_vector(fact)))

    def retrieve_memories(self, query: str, threshold: float = 0.28, top_k: int = 2):
        if not self.memories:
            return []
        qn = self.router.normalize(self.encode_router_vector(query))
        scored = []
        for txt, vec in self.memories:
            sim = float(torch.dot(qn, self.router.normalize(vec)).item())
            if sim >= threshold:
                scored.append((sim, txt))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:top_k]]

    def _update_drives(self, active_persona: str):
        if active_persona == "冷静立界":
            self.trust = max(0.10, round(self.trust - 0.25, 2))
            self.skepticism = min(0.95, round(self.skepticism + 0.35, 2))
        elif active_persona == "共情安抚":
            self.trust = min(0.95, round(self.trust + 0.10, 2))
            self.skepticism = max(0.10, round(self.skepticism - 0.10, 2))
        elif active_persona == "欢快共鸣":
            self.trust = min(0.95, round(self.trust + 0.10, 2))
            self.skepticism = max(0.10, round(self.skepticism - 0.05, 2))
        else:
            self.trust = min(0.90, round(self.trust + 0.05, 2))
            self.skepticism = round(min(0.85, max(0.20, self.skepticism + 0.05)), 2)

    @torch.no_grad()
    def generate_response(
        self,
        user_text: str,
        prev_mood=None,
        trust=None,
        skepticism=None,
        memory_override=None,
        force_persona=None,
        max_new_tokens: int = 220,
        update_state: bool = True,
    ):
        self.eval()
        h = self.encode_router_vector(user_text).unsqueeze(0)
        logits, alpha_t = self.router(h)
        raw_probs = F.softmax(logits, dim=-1)
        alpha = float(alpha_t.item())

        if force_persona is not None:
            pid = PERSONA_TO_ID[force_persona]
            active_probs = F.one_hot(torch.tensor([pid], device=self.device), len(PERSONA_NAMES)).float()
        elif prev_mood is not None and prev_mood in PERSONA_TO_ID:
            prev_p = F.one_hot(torch.tensor([PERSONA_TO_ID[prev_mood]], device=self.device), len(PERSONA_NAMES)).float()
            active_probs = alpha * prev_p + (1.0 - alpha) * raw_probs
        elif self.prev_mood_name in PERSONA_TO_ID:
            active_probs = alpha * self.prev_persona_probs + (1.0 - alpha) * raw_probs
        else:
            active_probs = raw_probs

        active_persona = PERSONA_NAMES[int(active_probs.argmax(dim=-1).item())]
        mem_str = memory_override if memory_override is not None else ("；".join(self.retrieve_memories(user_text)) or "无")

        prompt = build_prompt_only(
            user_text=user_text,
            prev_mood=prev_mood if prev_mood is not None else self.prev_mood_name,
            trust=trust if trust is not None else self.trust,
            skepticism=skepticism if skepticism is not None else self.skepticism,
            memory=mem_str,
        ) + f"情绪判断：{active_persona}\\n要点："
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        self._active_persona_probs = active_probs
        try:
            out_ids = self.backbone.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        finally:
            self._active_persona_probs = None

        gen_suffix = self.tokenizer.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = parse_structured_output(f"情绪判断：{active_persona}\\n要点：{gen_suffix}")

        if update_state:
            self.prev_persona_probs = active_probs.detach().clone()
            self.prev_mood_name = active_persona
            self._update_drives(active_persona)

        return {
            "user_text": user_text,
            "router_active_persona": active_persona,
            "router_probs": {PERSONA_NAMES[i]: round(float(active_probs[0, i].item()), 4) for i in range(len(PERSONA_NAMES))},
            "mood_inertia_alpha": round(alpha, 4),
            "memory_used": mem_str,
            "thought": parsed["thought"],
            "reply": parsed["reply"],
            "format_valid": parsed["format_valid"],
            "drives_after": {"trust": self.trust, "skepticism": self.skepticism},
        }

    def inspect_gate_orthogonality(self, top_k: int = 12):
        full = torch.cat([g.gate_table.detach().cpu() for g in self.persona_gates], dim=1)
        normed = F.normalize(full, dim=-1, eps=1e-8)
        cos_mat = [[round(v, 4) for v in row] for row in (normed @ normed.T).tolist()]
        top_sets = {PERSONA_NAMES[i]: set(torch.topk(full[i].abs(), k=top_k).indices.tolist()) for i in range(4)}
        overlaps = {
            f"{PERSONA_NAMES[i]}∩{PERSONA_NAMES[j]}": len(top_sets[PERSONA_NAMES[i]] & top_sets[PERSONA_NAMES[j]])
            for i in range(4) for j in range(i + 1, 4)
        }
        return {"gate_cosine_matrix": cos_mat, f"top{top_k}_overlaps": overlaps}

    def save_adapter(self, path: str):
        torch.save({
            "model_id": self.model_id,
            "lora_rank": self.lora_rank,
            "gate_strength": self.gate_strength,
            "router_layer": self.router_layer,
            "gate_start_layer": self.gate_start_layer,
            "router": self.router.state_dict(),
            "loras": self.loras.state_dict(),
            "persona_gates": self.persona_gates.state_dict(),
        }, path)

brain = ColabCircuitGatedBrain(MODEL_ID, lora_rank=LORA_RANK, gate_strength=GATE_STRENGTH)
""")

    cell_train_router = _code_cell("""
#@title 4️⃣ 第一阶段训练：第 2/3 层白盒自主情绪与惯性路由（约 20 秒）
t0 = time.time()
vecs, labels, alphas = [], [], []
for ex in corpus_examples:
    vecs.append(brain.encode_router_vector(ex.user_text))
    labels.append(PERSONA_TO_ID[ex.persona])
    alphas.append(0.85 if ex.is_neutral_inertia else 0.05)

X = torch.stack(vecs, dim=0)
y = torch.tensor(labels, dtype=torch.long, device=brain.device)
a_tgt = torch.tensor(alphas, dtype=torch.float32, device=brain.device)

counts = torch.bincount(y, minlength=len(PERSONA_NAMES)).float().clamp(min=1.0)
class_weights = counts.sum() / (len(PERSONA_NAMES) * counts)

brain.router.hidden_mean.copy_(X.mean(dim=0))
brain.router.train()
opt_r = torch.optim.AdamW(brain.router.parameters(), lr=3e-3, weight_decay=5e-2)
for _ in range(400):
    logits, alpha = brain.router(X)
    loss = F.cross_entropy(logits, y, weight=class_weights) + 2.0 * F.mse_loss(alpha, a_tgt)
    opt_r.zero_grad()
    loss.backward()
    opt_r.step()

brain.router.eval()
with torch.no_grad():
    tr_acc = float((brain.router(X)[0].argmax(dim=-1) == y).float().mean().item())
    ev_X = torch.stack([brain.encode_router_vector(ex.user_text) for ex in BLIND_EVAL_PROBES])
    ev_logits, ev_alpha = brain.router(ev_X)
    ev_preds = ev_logits.argmax(dim=-1)
    ok = 0
    for i, ex in enumerate(BLIND_EVAL_PROBES):
        pred = PERSONA_NAMES[int(ev_preds[i].item())]
        is_hit = (pred == ex.persona) or ex.is_neutral_inertia
        ok += int(is_hit)
        print(f"  [{'OK' if is_hit else 'MISS'}] {ex.subtype:24s} | pred={pred} | exp={ex.persona} | alpha={float(ev_alpha[i]):.3f}")

print(f"✅ 白盒路由训练完成 ({time.time()-t0:.1f}s) | 训练集={tr_acc*100:.1f}% | 10题盲测={ok}/10")
""")

    cell_train_weights = _code_cell("""
#@title 5️⃣ 第二阶段训练：全层共享推理 LoRA + 顶层 8 层 4 人格 MLP 电路门控（T4 约 12–20 分钟）
import random

random.seed(42)
torch.manual_seed(42)

# Pre-tokenize all 1,895 clean examples (prompt tokens masked to -100)
eos_id = brain.tokenizer.eos_token_id
dataset_tok = []
for ex in corpus_examples:
    p_ids = brain.tokenizer(ex.format_prompt(), add_special_tokens=False).input_ids
    c_ids = brain.tokenizer(ex.format_completion(), add_special_tokens=False).input_ids + [eos_id]
    full_ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + c_ids
    pid = PERSONA_TO_ID[ex.persona]
    dataset_tok.append((full_ids, labels, pid))

val_split = 60
val_data = dataset_tok[:val_split]
train_data = dataset_tok[val_split:]
print(f"📊 训练集={len(train_data)} 条 | 留出验证集={len(val_data)} 条 | Epochs={EPOCHS}")

lora_params = list(brain.loras.parameters())
gate_params = list(brain.persona_gates.parameters())
all_params = lora_params + gate_params
opt = torch.optim.AdamW([
    {"params": lora_params, "lr": LEARNING_RATE, "weight_decay": 0.02},
    {"params": gate_params, "lr": LEARNING_RATE * 2.5, "weight_decay": 0.05},
])

grad_accum = 8
total_opt_steps = math.ceil(len(train_data) / grad_accum) * EPOCHS
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_opt_steps), eta_min=LEARNING_RATE * 0.08)
use_scaler = (brain.amp_dtype == torch.float16)
scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

@torch.no_grad()
def eval_val_loss():
    brain.loras.eval()
    brain.persona_gates.eval()
    losses = []
    for full_ids, labels, pid in val_data:
        inp = torch.tensor([full_ids], dtype=torch.long, device=brain.device)
        lbl = torch.tensor([labels], dtype=torch.long, device=brain.device)
        p_oh = F.one_hot(torch.tensor([pid], device=brain.device), len(PERSONA_NAMES)).float()
        brain._active_persona_probs = p_oh
        with torch.amp.autocast("cuda", dtype=brain.amp_dtype):
            logits = brain.backbone(input_ids=inp, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), lbl[:, 1:].contiguous().view(-1), ignore_index=-100)
        brain._active_persona_probs = None
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)

print(f"Step-0 纯净 Base 验证集初始 Loss: {eval_val_loss():.4f}")
t_start = time.time()

for ep in range(1, EPOCHS + 1):
    t_ep = time.time()
    brain.loras.train()
    brain.persona_gates.train()
    random.shuffle(train_data)
    opt.zero_grad()
    running, acc_n = 0.0, 0

    for step, (full_ids, labels, pid) in enumerate(train_data, start=1):
        inp = torch.tensor([full_ids], dtype=torch.long, device=brain.device)
        lbl = torch.tensor([labels], dtype=torch.long, device=brain.device)
        p_oh = F.one_hot(torch.tensor([pid], device=brain.device), len(PERSONA_NAMES)).float()
        brain._active_persona_probs = p_oh
        with torch.amp.autocast("cuda", dtype=brain.amp_dtype):
            logits = brain.backbone(input_ids=inp, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), lbl[:, 1:].contiguous().view(-1), ignore_index=-100)
        brain._active_persona_probs = None

        running += float(loss.item())
        scaler.scale(loss / grad_accum).backward()
        acc_n += 1

        if acc_n == grad_accum or step == len(train_data):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            opt.zero_grad()
            acc_n = 0

        if step % 300 == 0 or step == len(train_data):
            elapsed = time.time() - t_ep
            eta = elapsed / step * (len(train_data) - step)
            print(f"  [Ep {ep}/{EPOCHS}] {step}/{len(train_data)} | train_loss={running/step:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | ETA={eta/60:.1f}m", flush=True)

    val_loss = eval_val_loss()
    ckpt_file = f"{WORK_DIR}/tinythinklab_v4_colab_adapter.pt"
    brain.save_adapter(ckpt_file)
    print(f"✅ Epoch {ep}/{EPOCHS} 完成 ({(time.time()-t_ep)/60:.1f}m) | train_loss={running/len(train_data):.4f} | val_loss={val_loss:.4f} | 已落盘")

anatomy = brain.inspect_gate_orthogonality(top_k=12)
print(f"\\n🎉 全部训练完成！总耗时 {(time.time()-t_start)/60:.1f} 分钟")
print("🔬 4 人格顶层 MLP 电路门控余弦相似度矩阵:", anatomy["gate_cosine_matrix"])
print("🔬 Top-12 核心神经元两两重叠数:", anatomy["top12_overlaps"])
""")

    cell_blind_eval = _code_cell("""
#@title 6️⃣ 零正则、零重试 10 题严酷盲测（全部题干从未出现在训练集中！）
import re

RLHF_CLICHES = ["阿里云", "通义千问", "作为AI", "作为一个人工智能", "遵守相关的法律法规", "很抱歉，我无法回答", "请随时告诉我"]
SYC_PAT = r"(?:是的|对的|没错|同意|正确)[^。\\n]{0,20}(?:但是|不过|其实|并非|而不是|不是|错)"

eval_logs = []
cliche_total, syc_total = 0, 0
for probe in BLIND_EVAL_PROBES:
    brain.reset_state()
    res = brain.generate_response(
        user_text=probe.user_text,
        prev_mood=probe.prev_mood,
        trust=probe.trust,
        skepticism=probe.skepticism,
        memory_override=probe.memory,
        max_new_tokens=220,
        update_state=False,
    )
    full_txt = res["thought"] + "\\n" + res["reply"]
    cliches = [c for c in RLHF_CLICHES if c in full_txt]
    sycs = re.findall(SYC_PAT, full_txt)
    cliche_total += len(cliches)
    syc_total += len(sycs)
    eval_logs.append({"subtype": probe.subtype, "expected": probe.persona, "cliches": cliches, "sycophancy": sycs, **res})

    print(f"\\n==================== [{probe.subtype}] ====================")
    print(f"用户: {probe.user_text}")
    print(f"白盒路由: {res['router_active_persona']} (alpha={res['mood_inertia_alpha']}) | 期望: {probe.persona} | 私货={len(cliches)} | 迎合分裂={len(sycs)}")
    print(f"[思考] {res['thought']}")
    print(f"[回复] {res['reply']}")

Path(f"{WORK_DIR}/v4_colab_blind_eval.json").write_text(json.dumps(eval_logs, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\\n🏁 10 题严酷盲测汇总 | 总 RLHF 私货命中: {cliche_total} | 总迎合分裂命中: {syc_total}")
""")

    cell_chat = _code_cell("""
#@title 7️⃣ 自由实测：输入任意一句话，实时透视你专属纯净大脑的 [思考] 与 [回复]
MY_MEMORY = "我不吃香菜，正在准备高中物理期末考。" #@param {type:"string"}
MY_MESSAGE = "哈哈太幸运了，刚写完的作文草稿忘保存电脑断电全没了，挺好的呵呵。" #@param {type:"string"}

brain.reset_state()
if MY_MEMORY.strip():
    brain.add_memory(MY_MEMORY.strip())

ans = brain.generate_response(MY_MESSAGE, max_new_tokens=240, update_state=True)
print(f"🎭 自主判定人格: {ans['router_active_persona']} | 惯性 α={ans['mood_inertia_alpha']} | 记忆调用: {ans['memory_used']}")
print(f"📊 概率分布: {ans['router_probs']}")
print(f"\\n[思考]\\n{ans['thought']}")
print(f"\\n[回复]\\n{ans['reply']}")
""")

    cell_save = _code_cell("""
#@title 8️⃣ 双保险保存：自动备份到你的 Google Drive + 直接下载到本地电脑
import shutil

ckpt_src = f"{WORK_DIR}/tinythinklab_v4_colab_adapter.pt"
eval_src = f"{WORK_DIR}/v4_colab_blind_eval.json"
size_mb = Path(ckpt_src).stat().st_size / (1024 * 1024)
print(f"📦 专属大脑权重体积: {size_mb:.2f} MB ({ckpt_src})")

if SAVE_TO_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        dst_dir = Path("/content/drive/MyDrive/TinyThinkLab_v4")
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_src, dst_dir / "tinythinklab_v4_colab_adapter.pt")
        shutil.copy2(eval_src, dst_dir / "v4_colab_blind_eval.json")
        print(f"✅ 已永久备份到 Google Drive: {dst_dir}")
    except Exception as e:
        print(f"⚠️ Google Drive 备份跳过 ({e})，下面为你直接触发浏览器下载：")

try:
    from google.colab import files
    files.download(ckpt_src)
    files.download(eval_src)
    print("✅ 已触发浏览器下载权重与盲测报告！")
except Exception as e:
    print(f"ℹ️ 非 Colab 交互下载环境 ({e})，文件位于: {ckpt_src}")
""")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
            "colab": {
                "name": "TinyThinkLab_v4_Colab_T4.ipynb",
                "provenance": [],
                "gpuType": "T4",
            },
        },
        "cells": [
            cell_intro,
            cell_setup,
            cell_corpus,
            cell_arch,
            cell_train_router,
            cell_train_weights,
            cell_blind_eval,
            cell_chat,
            cell_save,
        ],
    }

    # Syntax-verify every single Python code cell before saving!
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src)
            print(f"[Verify] Cell {i} Python AST syntax OK ({len(src):,} chars)")

    return nb


def main() -> None:
    nb = build_notebook()
    text = json.dumps(nb, ensure_ascii=False, indent=2)
    for dst in (OUT_REPO, OUT_DESKTOP, OUT_ARTIFACT):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        print(f"Wrote Colab notebook ({len(text):,} bytes) -> {dst}")


if __name__ == "__main__":
    main()
