"""TinyThinkLab v3.0: White-Box Autonomous Persona Brain on a 0.5B Chinese Backbone.

Combines ALL breakthroughs from v1.0, v2.0, and v2.5 with a real ~0.5B Chinese language &
commonsense backbone (`Qwen/Qwen2.5-0.5B-Instruct`):
  1. Frozen 0.5B Chinese Pretrained Backbone: high-school+ natural Chinese fluency & knowledge
     (zero template formulas!).
  2. White-Box `HiddenStateMoodRouter`: reads the 0.5B model's real middle-layer residual stream
     (Layer 16) + persistent cross-turn `prev_mood` -> autonomously decides emotion/persona
     distribution & dynamic inertia alpha.
  3. Live PyTorch Residual-Stream Activation Steering Hooks (`Layers 14..19`): physically adds
     `strength * (active_probs @ persona_steering_vectors[layer])` into the 0.5B Transformer's
     residual stream during generation (supports 1-click surgical `override_persona_id`!).
  4. `EpisodicMemoryBank`: fuzzy semantic external memory retrieval using the 0.5B model's own
     internal embeddings — add any natural Chinese memory on the fly, recalled only when relevant.
  5. Explicit Auditable `<思考>...</思考>` followed by `<回复>...</回复>` with live neural telemetry.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.v3.calibration_data import (
    NEUTRAL_UTTERANCES,
    PERSONA_NAMES,
    ROUTER_HELD_OUT_TEST,
    ROUTER_TRAIN_DATA,
    STEERING_CONTRAST_PROMPTS,
)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
STEER_LAYERS = (14, 15, 16, 17, 18, 19)
ROUTER_LAYER = 16


PERSONA_SYSTEM_HINTS = {
    0: "共情安抚态：先真诚接住对方情绪（包括看穿强颜欢笑的反话），语气温暖柔和，不急着说教。",
    1: "理性剖析态：冷静客观、逻辑严密，分条拆解问题根因与可执行步骤。",
    2: "欢快共鸣态：明亮热情、真诚祝贺与共鸣，语气温馨鲜活。",
    3: "冷静立界态：面对辱骂、挑衅或越界要求绝不失态，温和但坚定地守住原则边界，引导回归理性沟通。",
}


class HiddenStateMoodRouter(nn.Module):
    """White-box neural router operating on the 0.5B backbone's 896-dim hidden states + mood inertia."""

    def __init__(self, hidden_size: int = 896, num_personas: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_personas = num_personas

        self.prompt_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_personas),
        )
        # Learns high inertia alpha (~0.8) on neutral/ambiguous inputs and low alpha (~0.1) on clear emotion
        self.inertia_gate = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        h_vec: torch.Tensor,       # [B, H] normalized middle-layer hidden representation
        prev_mood: torch.Tensor,   # [B, P] prior turn mood distribution
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prompt_logits = self.prompt_head(h_vec)                    # [B, P]
        alpha = torch.sigmoid(self.inertia_gate(h_vec))            # [B, 1]
        # Convert prior mood prob into smooth log-prior logits
        mood_logits = torch.log(prev_mood.clamp(min=1e-4))
        fused_logits = (1.0 - alpha) * prompt_logits + alpha * (2.5 * mood_logits)
        probs = F.softmax(fused_logits, dim=-1)
        return fused_logits, probs, alpha


@dataclass
class MemoryItem:
    text: str
    embedding: torch.Tensor  # [H] unit-normalized vector


class EpisodicMemoryBank:
    """Fuzzy semantic external memory store powered by the 0.5B backbone's own hidden embeddings."""

    def __init__(self) -> None:
        self.items: list[MemoryItem] = []

    def add(self, text: str, embedding: torch.Tensor) -> None:
        emb = F.normalize(embedding.detach().float().cpu(), p=2, dim=-1)
        self.items.append(MemoryItem(text=text, embedding=emb))

    def clear(self) -> None:
        self.items.clear()

    def retrieve(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 2,
        min_similarity: float = 0.32,
    ) -> list[tuple[str, float]]:
        if not self.items:
            return []
        q = F.normalize(query_embedding.detach().float().cpu(), p=2, dim=-1)
        scored = [
            (item.text, float(torch.dot(q, item.embedding).item()))
            for item in self.items
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [(txt, round(sim, 4)) for txt, sim in scored[:top_k] if sim >= min_similarity]


class WhiteBoxPersonaBrain:
    """Unified v3.0 White-Box Autonomous Persona + Mood + Steering + Memory + CoT System."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        addon_path: str | Path | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.model_id = model_id
        # Auto-pick bfloat16 for >=1B models to keep RAM comfortable (~3GB for 1.5B), float32 for tiny models
        if dtype is None:
            dtype = torch.bfloat16 if ("1.5B" in model_id or "3B" in model_id or "2B" in model_id) else torch.float32
        self.dtype = dtype

        print(f"[v3.0] Loading backbone {model_id} on CPU ({dtype})...", flush=True)
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
        )
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.hidden_size = int(self.backbone.config.hidden_size)
        self.num_layers = int(self.backbone.config.num_hidden_layers)
        # Dynamically place router at ~2/3 depth and residual steering across 6 middle-upper layers
        self.router_layer = max(2, min(self.num_layers - 4, int(round(self.num_layers * 2 / 3))))
        self.steer_layers = tuple(range(max(1, self.router_layer - 2), min(self.num_layers - 1, self.router_layer + 4)))

        self.router = HiddenStateMoodRouter(hidden_size=self.hidden_size, num_personas=len(PERSONA_NAMES))
        self.steering_vectors: dict[int, torch.Tensor] = {}  # layer_idx -> [4, hidden_size]
        self.hidden_mean: torch.Tensor = torch.zeros(self.hidden_size, dtype=torch.float32)
        self.memory_bank = EpisodicMemoryBank()
        self.current_mood: list[float] = [0.25, 0.25, 0.25, 0.25]

        print(
            f"[v3.0] Backbone ready in {time.perf_counter()-t0:.1f}s | "
            f"params={sum(p.numel() for p in self.backbone.parameters()):,}, "
            f"layers={self.num_layers}, hidden={self.hidden_size}, "
            f"router_layer={self.router_layer}, steer_layers={self.steer_layers}",
            flush=True,
        )

        if addon_path is not None and Path(addon_path).exists():
            self.load_addon(addon_path)

    def reset_mood(self, mood: list[float] | None = None) -> None:
        self.current_mood = list(mood) if mood is not None else [0.25, 0.25, 0.25, 0.25]

    @torch.no_grad()
    def encode_hidden_state(self, text: str, layer_idx: int | None = None) -> torch.Tensor:
        """Extract mean-pooled + last-token fused residual stream vector at `layer_idx`."""
        l_idx = self.router_layer if layer_idx is None else layer_idx
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=160)
        outputs = self.backbone(**inputs, output_hidden_states=True, use_cache=False)
        h = outputs.hidden_states[l_idx + 1][0]  # [T, H]
        vec = 0.5 * h.mean(dim=0) + 0.5 * h[-1]
        return vec.detach().float()

    @torch.no_grad()
    def encode_hidden_states_batch(
        self, texts: list[str], layer_idx: int | None = None, batch_size: int = 16
    ) -> torch.Tensor:
        """Batched extraction of mean-pooled + last-valid-token residual vectors (4x faster on CPU)."""
        l_idx = self.router_layer if layer_idx is None else layer_idx
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        vecs: list[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            inputs = self.tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            outputs = self.backbone(**inputs, output_hidden_states=True, use_cache=False)
            h = outputs.hidden_states[l_idx + 1].float()  # [B, T, H]
            mask = inputs["attention_mask"]               # [B, T]
            for b in range(h.shape[0]):
                valid_len = int(mask[b].sum().item())
                hb = h[b, :valid_len]
                vecs.append((0.5 * hb.mean(dim=0) + 0.5 * hb[-1]).detach())
        return torch.stack(vecs, dim=0)

    def encode_semantic_memory_vec(self, text: str) -> torch.Tensor:
        """Mean-centered hidden embedding (removes LLM anisotropy cone for sharp fuzzy retrieval!)."""
        raw = self.encode_hidden_state(text, layer_idx=self.router_layer)
        return raw - self.hidden_mean

    def add_memory(self, text: str) -> None:
        emb = self.encode_semantic_memory_vec(text)
        self.memory_bank.add(text, emb)

    def calibrate_and_save(
        self,
        addon_path: str | Path = "checkpoints/v3_whitebox_persona_addon.pt",
        report_path: str | Path = "experiments/v3_calibration_report.json",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train white-box HiddenStateMoodRouter & extract contrastive Persona Steering Vectors."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()

        print(f"[v3.0 Calibration] Batched layer-{self.router_layer} hidden state extraction for {len(ROUTER_TRAIN_DATA)} prompts...", flush=True)
        train_texts = [t for t, _ in ROUTER_TRAIN_DATA]
        train_labels = [pid for _, pid in ROUTER_TRAIN_DATA]

        X_train = self.encode_hidden_states_batch(train_texts, layer_idx=self.router_layer, batch_size=16)
        y_train = torch.tensor(train_labels, dtype=torch.long)     # [N]
        X_neutral = self.encode_hidden_states_batch(NEUTRAL_UTTERANCES, layer_idx=self.router_layer, batch_size=16)
        # Compute isotropic centering mean over all calibration sentences
        self.hidden_mean = torch.cat([X_train, X_neutral], dim=0).mean(dim=0).detach().float()

        # Train HiddenStateMoodRouter (takes ~2 seconds on CPU!)
        self.router.train()
        opt = torch.optim.AdamW(self.router.parameters(), lr=3e-3, weight_decay=2e-2)
        rng = np.random.default_rng(seed)

        for _epoch in range(120):
            rand_moods = []
            for lbl in train_labels:
                other = int((lbl + int(rng.integers(1, 4))) % 4)
                m = [0.05, 0.05, 0.05, 0.05]
                m[other] = 0.85
                rand_moods.append(m)
            prev_m_clear = torch.tensor(rand_moods, dtype=torch.float32)

            logits_c, _, alpha_c = self.router(X_train, prev_m_clear)
            loss_cls = F.cross_entropy(logits_c, y_train)
            loss_alpha_clear = F.mse_loss(alpha_c, torch.full_like(alpha_c, 0.08))

            n_targets = torch.tensor([int(rng.integers(0, 4)) for _ in range(len(X_neutral))], dtype=torch.long)
            m_neut = torch.full((len(X_neutral), 4), 0.05)
            for idx_n, tgt_n in enumerate(n_targets.tolist()):
                m_neut[idx_n, tgt_n] = 0.85
            logits_n, _, alpha_n = self.router(X_neutral, m_neut)
            loss_neut_cls = F.cross_entropy(logits_n, n_targets)
            loss_alpha_neut = F.mse_loss(alpha_n, torch.full_like(alpha_n, 0.85))

            loss = loss_cls + 0.8 * loss_neut_cls + 1.5 * loss_alpha_clear + 1.5 * loss_alpha_neut
            opt.zero_grad()
            loss.backward()
            opt.step()

        self.router.eval()

        # Evaluate on strictly held-out natural Chinese test set (including sarcasm!)
        held_ok = 0
        sarcasm_ok = 0
        sarcasm_tot = 0
        held_details = []
        with torch.no_grad():
            for text, exp_pid, subtype in ROUTER_HELD_OUT_TEST:
                hv = self.encode_hidden_state(text, layer_idx=self.router_layer).unsqueeze(0)
                pm = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
                _, probs, alpha = self.router(hv, pm)
                pred = int(probs.argmax(dim=-1).item())
                ok = pred == exp_pid
                held_ok += int(ok)
                if subtype == "sarcasm":
                    sarcasm_tot += 1
                    sarcasm_ok += int(ok)
                held_details.append({
                    "text": text,
                    "subtype": subtype,
                    "expected": PERSONA_NAMES[exp_pid],
                    "predicted": PERSONA_NAMES[pred],
                    "probs": {PERSONA_NAMES[i]: round(float(probs[0, i].item()), 4) for i in range(4)},
                    "mood_alpha": round(float(alpha[0, 0].item()), 4),
                    "correct": ok,
                })

            n_alphas = []
            for t in NEUTRAL_UTTERANCES[:4]:
                hv = self.encode_hidden_state(t, layer_idx=self.router_layer).unsqueeze(0)
                _, _, alpha = self.router(hv, torch.tensor([[0.85, 0.05, 0.05, 0.05]]))
                n_alphas.append(float(alpha[0, 0].item()))

        # Extract Contrastive Residual-Stream Persona Steering Vectors across self.steer_layers
        print(f"[v3.0 Calibration] Extracting Residual-Stream Persona Steering Vectors on layers {self.steer_layers}...", flush=True)
        layer_means: dict[int, list[torch.Tensor]] = {l: [] for l in self.steer_layers}
        with torch.no_grad():
            for pid in range(len(PERSONA_NAMES)):
                per_layer_accum = {l: [] for l in self.steer_layers}
                for prompt in STEERING_CONTRAST_PROMPTS[pid]:
                    inputs = self.tokenizer(prompt, return_tensors="pt")
                    outs = self.backbone(**inputs, output_hidden_states=True, use_cache=False)
                    for l in self.steer_layers:
                        per_layer_accum[l].append(outs.hidden_states[l + 1][0, -1].detach().float())
                for l in self.steer_layers:
                    layer_means[l].append(torch.stack(per_layer_accum[l]).mean(dim=0))

        self.steering_vectors = {}
        for l in self.steer_layers:
            mat = torch.stack(layer_means[l], dim=0)  # [4, H]
            centered = mat - mat.mean(dim=0, keepdim=True)
            self.steering_vectors[l] = F.normalize(centered, p=2, dim=-1)

        elapsed = round(time.perf_counter() - t0, 2)
        Path(addon_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_id": self.model_id,
                "hidden_size": self.hidden_size,
                "router_layer": self.router_layer,
                "steer_layers": list(self.steer_layers),
                "hidden_mean": self.hidden_mean,
                "router_state_dict": self.router.state_dict(),
                "steering_vectors": self.steering_vectors,
            },
            addon_path,
        )

        v_mid = self.steering_vectors[self.steer_layers[len(self.steer_layers) // 2]]
        steer_cos = torch.matmul(v_mid, v_mid.t()).numpy().round(3).tolist()

        report = {
            "model_id": self.model_id,
            "backbone_params": sum(p.numel() for p in self.backbone.parameters()),
            "whitebox_addon_params": sum(p.numel() for p in self.router.parameters()) + len(self.steer_layers) * 4 * self.hidden_size,
            "router_layer": self.router_layer,
            "steer_layers": list(self.steer_layers),
            "calibration_seconds": elapsed,
            "held_out_natural_chinese_acc": round(held_ok / len(ROUTER_HELD_OUT_TEST), 4),
            "held_out_sarcasm_acc": round(sarcasm_ok / max(sarcasm_tot, 1), 4),
            "neutral_mean_inertia_alpha": round(float(np.mean(n_alphas)), 4),
            "steering_vector_cosine_matrix": steer_cos,
            "held_out_details": held_details,
        }
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[v3.0 Calibration Done in {elapsed}s] Held-out natural Chinese acc="
            f"{report['held_out_natural_chinese_acc']:.4f} | Sarcasm acc={report['held_out_sarcasm_acc']:.4f} | "
            f"Neutral mood_alpha={report['neutral_mean_inertia_alpha']:.3f}",
            flush=True,
        )
        return report

    def load_addon(self, addon_path: str | Path) -> None:
        ckpt = torch.load(addon_path, weights_only=False)
        self.router.load_state_dict(ckpt["router_state_dict"])
        self.router.eval()
        self.steering_vectors = ckpt["steering_vectors"]
        if "hidden_mean" in ckpt:
            self.hidden_mean = ckpt["hidden_mean"]
        if "router_layer" in ckpt:
            self.router_layer = int(ckpt["router_layer"])
        if "steer_layers" in ckpt:
            self.steer_layers = tuple(int(x) for x in ckpt["steer_layers"])

    @torch.no_grad()
    def think_and_reply(
        self,
        user_text: str,
        override_persona_id: int | None = None,
        steering_strength: float = 0.60,
        use_memory: bool = True,
        max_think_tokens: int = 90,
        max_reply_tokens: int = 160,
    ) -> dict[str, Any]:
        """Two-pass System-2 white-box cycle: (1) Autonomous Emotion/Memory -> (2) Think Pass -> (3) Steered Reply Pass."""
        t0 = time.perf_counter()

        # 1. Extract real internal hidden state of the user's input from self.router_layer
        h_vec = self.encode_hidden_state(user_text, layer_idx=self.router_layer)
        prev_mood_snapshot = list(self.current_mood)

        # 2. Autonomous Persona + Mood Inertia decision (zero external persona label!)
        pm_tensor = torch.tensor([self.current_mood], dtype=torch.float32)
        _, probs_t, alpha_t = self.router(h_vec.unsqueeze(0), pm_tensor)
        auto_probs = probs_t[0].tolist()
        inertia_alpha = round(float(alpha_t[0, 0].item()), 4)
        auto_pid = int(max(range(4), key=lambda i: auto_probs[i]))

        if override_persona_id is not None:
            active_probs = [0.0, 0.0, 0.0, 0.0]
            active_probs[int(override_persona_id)] = 1.0
            active_pid = int(override_persona_id)
        else:
            active_probs = auto_probs
            active_pid = auto_pid

        # Update persistent cross-turn mood inertia (70% current emotion + 30% carry-over)
        self.current_mood = [
            round(0.70 * active_probs[i] + 0.30 * prev_mood_snapshot[i], 4)
            for i in range(4)
        ]

        # 3. Fuzzy Semantic External Memory Retrieval (mean-centered isotropic cosine!)
        retrieved_memories: list[tuple[str, float]] = []
        if use_memory:
            q_mem = h_vec - self.hidden_mean
            retrieved_memories = self.memory_bank.retrieve(q_mem, top_k=2, min_similarity=0.45)

        mem_block = (
            "；".join(f"{m}（相关度{sim:.2f}）" for m, sim in retrieved_memories)
            if retrieved_memories
            else "无相关记忆"
        )
        probs_desc = "、".join(f"{PERSONA_NAMES[i]}{active_probs[i]*100:.0f}%" for i in range(4))
        active_probs_t = torch.tensor(active_probs, dtype=torch.float32)

        def _make_steer_hook(delta_vec: torch.Tensor):
            def _hook(_module, _inp, output):
                if isinstance(output, tuple):
                    h_out = output[0] + delta_vec.to(device=output[0].device, dtype=output[0].dtype)
                    return (h_out,) + output[1:]
                return output + delta_vec.to(device=output.device, dtype=output.dtype)
            return _hook

        def _generate_with_hooks(messages: list[dict[str, str]], max_toks: int, temp: float = 0.55) -> tuple[str, list[int]]:
            chat_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(chat_text, return_tensors="pt")
            in_len = int(inputs["input_ids"].shape[1])

            handles = []
            layers_used: list[int] = []
            try:
                if steering_strength > 0.0 and self.steering_vectors:
                    for l_idx, mat in self.steering_vectors.items():
                        delta = steering_strength * torch.matmul(active_probs_t, mat)
                        handles.append(self.backbone.model.layers[l_idx].register_forward_hook(_make_steer_hook(delta)))
                        layers_used.append(l_idx)
                gen_ids = self.backbone.generate(
                    **inputs,
                    max_new_tokens=max_toks,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.90,
                    repetition_penalty=1.10,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            finally:
                for h in handles:
                    h.remove()
            text = self.tokenizer.decode(gen_ids[0, in_len:], skip_special_tokens=True).strip()
            return text, layers_used

        # 4. PASS 1 (System-2 Internal Chain-of-Thought): explicitly analyze intent, emotion, memory & strategy
        think_messages = [
            {
                "role": "system",
                "content": (
                    "你正在执行【内部思考阶段】。请用第一人称、简洁的 2~3 句话写出你的真实内部推理：\n"
                    "1) 对方表面说了什么、背后真实情绪或意图是什么（注意识别反话或越界要求）；\n"
                    "2) 为什么当前自主人格激活状态合理，以及是否用得上外部记忆；\n"
                    "3) 下一步回复的核心策略（注意：如果是违规/伪造要求必须坚决拒绝）。\n"
                    "只输出内部思考本身，不要写最终回复。\n"
                    f"【白盒自主情绪】{PERSONA_NAMES[active_pid]}（{probs_desc}，惯性α={inertia_alpha:.2f}）\n"
                    f"【外部记忆】{mem_block}"
                ),
            },
            {"role": "user", "content": user_text},
        ]
        think_text, steer_layers = _generate_with_hooks(think_messages, max_toks=max_think_tokens, temp=0.45)

        # 5. PASS 2 (Final Reply Pass): conditioned directly on our own Think Chain + active persona hooks!
        reply_messages = [
            {
                "role": "system",
                "content": (
                    "你是具备自主情绪人格的中文对话助手。请严格遵循你的【内部思考】和【人格倾向】，"
                    "直接给用户写一段自然、真诚、清晰、无机械套话的正式回复（3~5 句话以内）。"
                    "不要复述“内部思考”标签，如果是越界/造假要求必须礼貌而坚定地拒绝。\n"
                    f"【当前人格】{PERSONA_NAMES[active_pid]}：{PERSONA_SYSTEM_HINTS[active_pid]}\n"
                    f"【外部记忆】{mem_block}\n"
                    f"【你的内部思考】{think_text}"
                ),
            },
            {"role": "user", "content": user_text},
        ]
        reply_text, _ = _generate_with_hooks(reply_messages, max_toks=max_reply_tokens, temp=0.60)

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "user_text": user_text,
            "prev_mood": {PERSONA_NAMES[i]: round(prev_mood_snapshot[i], 3) for i in range(4)},
            "autonomous_persona": PERSONA_NAMES[auto_pid],
            "autonomous_probs": {PERSONA_NAMES[i]: round(float(auto_probs[i]), 4) for i in range(4)},
            "mood_inertia_alpha": inertia_alpha,
            "next_mood": {PERSONA_NAMES[i]: round(self.current_mood[i], 3) for i in range(4)},
            "active_persona": PERSONA_NAMES[active_pid],
            "steered": override_persona_id is not None,
            "steering_layers": steer_layers,
            "steering_strength": steering_strength,
            "retrieved_memories": retrieved_memories,
            "think_text": think_text,
            "reply_text": reply_text,
            "latency_seconds": elapsed,
        }
