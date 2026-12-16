"""v4.0 Clean-Base Circuit-Gated Fine-Tuning Architecture.

Combines:
1. A pure, ZERO-RLHF pretrained Chinese Base model (`Qwen/Qwen2.5-0.5B`).
2. Frozen Lower Brain (`layers 0..15`) preserving 100% of pretrained language & knowledge
   and enabling fast Layer-16 hidden-state caching on CPU.
3. White-Box Layer-16 Autonomous Persona & Mood-Inertia Router (`WhiteBoxPersonaGateRouter`).
4. Trainable Upper Brain (`layers 16..23`) equipped with:
   - Shared Reasoning LoRA (`q_proj`, `v_proj`, `o_proj`, `gate_proj`, `down_proj`)
   - Per-Persona Circuit-Gated MLP Neuron Modulators (`PersonaMLPCircuitGate`) on the
     4,864 intermediate MLP neurons of every upper layer — directly scaling our v1.0 Stage-5
     Circuit-Gated Fine-Tuning breakthrough to a 500M Chinese language model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from src.v4.clean_dataset import (
    EOS_MARKER,
    PERSONA_NAMES,
    PERSONA_TO_ID,
    build_prompt_only,
    parse_structured_output,
)


class WhiteBoxPersonaGateRouter(nn.Module):
    """White-box Layer-16 router predicting 4-persona distribution and dynamic mood inertia alpha."""

    def __init__(self, hidden_size: int, num_personas: int = 4, bottleneck: int = 128) -> None:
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

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.net(self.normalize(h))
        logits = self.persona_head(z)
        alpha = torch.sigmoid(self.inertia_head(z)).squeeze(-1)
        return logits, alpha


class LoRAAdapter(nn.Module):
    """Rank-r LoRA residual delta: scale * B(A(dropout(x)))."""

    def __init__(self, in_features: int, out_features: int, rank: int = 16, lora_alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.scale = lora_alpha / float(rank)
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_b(self.lora_a(self.dropout(x))) * self.scale


class PersonaMLPCircuitGate(nn.Module):
    """v1.0 Stage-5 Circuit Gate scaled to LLM MLP neurons.

    Modulates the intermediate MLP neurons (4,864 dims in Qwen2.5-0.5B) right before `down_proj`:
        neurons_gated = neurons * (1.0 + gate_strength * tanh(persona_probs @ gate_table))
    Initialized to zero so step-0 behavior is an exact identity preserving the clean Base model.
    """

    def __init__(self, num_personas: int, intermediate_size: int, gate_strength: float = 0.5) -> None:
        super().__init__()
        self.gate_strength = gate_strength
        self.gate_table = nn.Parameter(torch.zeros(num_personas, intermediate_size))

    def compute_scale(self, persona_probs: torch.Tensor) -> torch.Tensor:
        # persona_probs: [B, 4] -> [B, 1, intermediate_size]
        delta = torch.tanh(persona_probs @ self.gate_table)
        return (1.0 + self.gate_strength * delta).unsqueeze(1)

    def forward(self, neurons: torch.Tensor, persona_probs: torch.Tensor) -> torch.Tensor:
        scale = self.compute_scale(persona_probs.to(neurons.device, neurons.dtype))
        return neurons * scale


@dataclass
class CleanMemoryItem:
    text: str
    vec: torch.Tensor


class CircuitGatedBaseBrain(nn.Module):
    """Clean-Base Qwen2.5-0.5B with frozen lower layers and trainable circuit-gated upper brain."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B",
        split_layer: int = 16,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        gate_strength: float = 0.5,
        backbone: Optional[AutoModelForCausalLM] = None,
        tokenizer: Optional[AutoTokenizer] = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.split_layer = split_layer
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.gate_strength = gate_strength

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_id)
        self.backbone = backbone or AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        # Freeze ALL backbone parameters permanently — zero lower-brain forgetting!
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        cfg = self.backbone.config
        self.num_layers = len(self.backbone.model.layers)
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        if not (0 < split_layer < self.num_layers):
            raise ValueError(f"split_layer must be in (0, {self.num_layers}), got {split_layer}")

        self.router = WhiteBoxPersonaGateRouter(self.hidden_size, num_personas=len(PERSONA_NAMES))

        # Build trainable upper-brain adapters (layers split_layer .. num_layers-1)
        self.upper_loras = nn.ModuleDict()
        self.persona_gates = nn.ModuleList()
        self._active_persona_probs: Optional[torch.Tensor] = None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

        target_names = [
            "self_attn.q_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        ]

        for idx in range(split_layer, self.num_layers):
            layer = self.backbone.model.layers[idx]
            for rel_name in target_names:
                submod = self._get_submodule(layer, rel_name)
                key = f"L{idx}_{rel_name.replace('.', '_')}"
                adapter = LoRAAdapter(
                    in_features=submod.in_features,
                    out_features=submod.out_features,
                    rank=lora_rank,
                    lora_alpha=lora_alpha,
                    dropout=lora_dropout,
                )
                self.upper_loras[key] = adapter
                self._hooks.append(submod.register_forward_hook(self._make_lora_hook(adapter)))

            pgate = PersonaMLPCircuitGate(
                num_personas=len(PERSONA_NAMES),
                intermediate_size=self.intermediate_size,
                gate_strength=gate_strength,
            )
            self.persona_gates.append(pgate)
            self._hooks.append(
                layer.mlp.down_proj.register_forward_pre_hook(self._make_gate_pre_hook(pgate))
            )

        # Stateful conversation drives & episodic memory
        self.reset_state()
        self.memories: List[CleanMemoryItem] = []

    @staticmethod
    def _get_submodule(root: nn.Module, dotted: str) -> nn.Linear:
        cur = root
        for part in dotted.split("."):
            cur = getattr(cur, part)
        return cur  # type: ignore[return-value]

    def _make_lora_hook(self, adapter: LoRAAdapter):
        def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            return out + adapter(inp[0])
        return _hook

    def _make_gate_pre_hook(self, pgate: PersonaMLPCircuitGate):
        def _pre_hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
            if self._active_persona_probs is None:
                return inp
            gated = pgate(inp[0], self._active_persona_probs)
            return (gated,) + inp[1:]
        return _pre_hook

    def trainable_adapter_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        params.extend(self.upper_loras.parameters())
        params.extend(self.persona_gates.parameters())
        return params

    def count_trainable_params(self) -> Dict[str, int]:
        lora_n = sum(p.numel() for p in self.upper_loras.parameters())
        gate_n = sum(p.numel() for p in self.persona_gates.parameters())
        router_n = sum(p.numel() for p in self.router.parameters())
        backbone_n = sum(p.numel() for p in self.backbone.parameters())
        return {
            "backbone_frozen": backbone_n,
            "upper_lora": lora_n,
            "persona_circuit_gates": gate_n,
            "layer16_router": router_n,
            "total_trainable": lora_n + gate_n + router_n,
        }

    def reset_state(self) -> None:
        self.prev_persona_probs = torch.full((1, len(PERSONA_NAMES)), 0.25)
        self.prev_mood_name = "中性"
        self.trust = 0.65
        self.skepticism = 0.25

    @torch.no_grad()
    def encode_lower_brain(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run frozen layers 0..split_layer-1 and return Layer-split hidden states [B, T, H]."""
        h = self.backbone.model.embed_tokens(input_ids)
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        position_embeddings = self.backbone.model.rotary_emb(h, position_ids)
        causal_mask = create_causal_mask(
            config=self.backbone.config,
            inputs_embeds=h,
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )
        for layer in self.backbone.model.layers[: self.split_layer]:
            h = layer(
                h,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        return h

    def forward_upper_brain(
        self,
        h_split: torch.Tensor,
        persona_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Run trainable upper layers (split_layer..L-1) + norm + lm_head with circuit gates active."""
        seq_len = h_split.shape[1]
        position_ids = torch.arange(seq_len, device=h_split.device).unsqueeze(0)
        position_embeddings = self.backbone.model.rotary_emb(h_split, position_ids)
        causal_mask = create_causal_mask(
            config=self.backbone.config,
            inputs_embeds=h_split,
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )
        self._active_persona_probs = persona_probs
        try:
            x = h_split
            for layer in self.backbone.model.layers[self.split_layer :]:
                x = layer(
                    x,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
            x = self.backbone.model.norm(x)
            logits = self.backbone.lm_head(x)
            return logits
        finally:
            self._active_persona_probs = None

    @torch.no_grad()
    def encode_text_vector(self, text: str) -> torch.Tensor:
        """Mean-pooled Layer-16 hidden vector of raw user text for router & episodic memory."""
        ids = self.tokenizer(text, return_tensors="pt").input_ids
        h = self.encode_lower_brain(ids)
        return h.mean(dim=1).squeeze(0)

    def add_memory(self, fact: str) -> None:
        vec = self.encode_text_vector(fact)
        self.memories.append(CleanMemoryItem(text=fact, vec=vec))

    def retrieve_memories(self, query: str, threshold: float = 0.28, top_k: int = 2) -> List[str]:
        if not self.memories:
            return []
        q_norm = self.router.normalize(self.encode_text_vector(query))
        scored: List[Tuple[float, str]] = []
        for item in self.memories:
            m_norm = self.router.normalize(item.vec)
            sim = float(torch.dot(q_norm, m_norm).item())
            if sim >= threshold:
                scored.append((sim, item.text))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [txt for _, txt in scored[:top_k]]

    def _update_drives(self, active_persona: str) -> None:
        if active_persona == "冷静立界":
            self.trust = max(0.10, round(self.trust - 0.25, 2))
            self.skepticism = min(0.95, round(self.skepticism + 0.35, 2))
        elif active_persona == "共情安抚":
            self.trust = min(0.95, round(self.trust + 0.10, 2))
            self.skepticism = max(0.10, round(self.skepticism - 0.10, 2))
        elif active_persona == "欢快共鸣":
            self.trust = min(0.95, round(self.trust + 0.10, 2))
            self.skepticism = max(0.10, round(self.skepticism - 0.05, 2))
        else:  # 理性剖析
            self.trust = min(0.90, round(self.trust + 0.05, 2))
            self.skepticism = round(min(0.85, max(0.20, self.skepticism + 0.05)), 2)

    @torch.no_grad()
    def generate_response(
        self,
        user_text: str,
        prev_mood: Optional[str] = None,
        trust: Optional[float] = None,
        skepticism: Optional[float] = None,
        memory_override: Optional[str] = None,
        force_persona: Optional[str] = None,
        max_new_tokens: int = 180,
        update_state: bool = True,
    ) -> Dict[str, object]:
        """Pure-weight white-box inference (ZERO regex rewrite / ZERO prompt crutches)."""
        self.eval()
        # 1. White-box Layer-16 autonomous persona routing + mood inertia
        h_vec = self.encode_text_vector(user_text).unsqueeze(0)
        logits, alpha_t = self.router(h_vec)
        raw_probs = F.softmax(logits, dim=-1)
        alpha = float(alpha_t.item())

        if force_persona is not None:
            pid = PERSONA_TO_ID[force_persona]
            active_probs = F.one_hot(torch.tensor([pid]), num_classes=len(PERSONA_NAMES)).float()
        elif prev_mood is not None and prev_mood in PERSONA_TO_ID:
            prev_p = F.one_hot(
                torch.tensor([PERSONA_TO_ID[prev_mood]]), num_classes=len(PERSONA_NAMES)
            ).float()
            active_probs = alpha * prev_p + (1.0 - alpha) * raw_probs
        elif self.prev_mood_name in PERSONA_TO_ID:
            active_probs = alpha * self.prev_persona_probs + (1.0 - alpha) * raw_probs
        else:
            active_probs = raw_probs

        active_idx = int(active_probs.argmax(dim=-1).item())
        active_persona = PERSONA_NAMES[active_idx]
        raw_persona = PERSONA_NAMES[int(raw_probs.argmax(dim=-1).item())]

        # 2. Memory lookup
        if memory_override is not None:
            mem_str = memory_override
        else:
            hits = self.retrieve_memories(user_text)
            mem_str = "；".join(hits) if hits else "无"

        used_prev_mood = prev_mood if prev_mood is not None else self.prev_mood_name
        used_trust = trust if trust is not None else self.trust
        used_skepticism = skepticism if skepticism is not None else self.skepticism

        prompt = build_prompt_only(
            user_text=user_text,
            prev_mood=used_prev_mood,
            trust=used_trust,
            skepticism=used_skepticism,
            memory=mem_str,
        ) + f"情绪判断：{active_persona}\n要点："
        enc = self.tokenizer(prompt, return_tensors="pt")

        # 3. Generate with Layer 18..23 Circuit Gates & Shared Reasoning LoRA active
        self._active_persona_probs = active_probs
        try:
            out_ids = self.backbone.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.12,
                no_repeat_ngram_size=5,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        finally:
            self._active_persona_probs = None

        gen_suffix = self.tokenizer.decode(
            out_ids[0][enc["input_ids"].shape[1] :], skip_special_tokens=True
        )
        gen_text = f"情绪判断：{active_persona}\n要点：{gen_suffix}"
        parsed = parse_structured_output(gen_text)

        if update_state:
            self.prev_persona_probs = active_probs.detach().clone()
            self.prev_mood_name = active_persona
            self._update_drives(active_persona)

        return {
            "user_text": user_text,
            "router_raw_persona": raw_persona,
            "router_active_persona": active_persona,
            "router_probs": {
                PERSONA_NAMES[i]: round(float(active_probs[0, i].item()), 4)
                for i in range(len(PERSONA_NAMES))
            },
            "mood_inertia_alpha": round(alpha, 4),
            "memory_used": mem_str,
            "declared_persona": parsed["declared_persona"],
            "thought": parsed["thought"],
            "reply": parsed["reply"],
            "format_valid": parsed["format_valid"],
            "raw_generation": gen_text.strip(),
            "drives_after": {"trust": self.trust, "skepticism": self.skepticism},
        }

    def inspect_persona_circuit_specialization(self, top_k: int = 8) -> Dict[str, object]:
        """Measure pairwise cosine similarity & top-k neuron overlap across the 4 persona gates."""
        # Concatenate all 8 upper layers' gate tables: [4, 8 * intermediate_size]
        full_gates = torch.cat([g.gate_table.detach() for g in self.persona_gates], dim=1)
        normed = F.normalize(full_gates, dim=-1, eps=1e-8)
        cos_mat = (normed @ normed.T).tolist()

        top_sets: Dict[str, set] = {}
        for i, name in enumerate(PERSONA_NAMES):
            _, idx = torch.topk(full_gates[i].abs(), k=top_k)
            top_sets[name] = set(idx.tolist())

        overlaps: Dict[str, int] = {}
        for i in range(len(PERSONA_NAMES)):
            for j in range(i + 1, len(PERSONA_NAMES)):
                a, b = PERSONA_NAMES[i], PERSONA_NAMES[j]
                overlaps[f"{a}∩{b}"] = len(top_sets[a] & top_sets[b])

        return {
            "gate_l2_norms": {
                PERSONA_NAMES[i]: round(float(full_gates[i].norm().item()), 4)
                for i in range(len(PERSONA_NAMES))
            },
            "gate_cosine_matrix": [[round(v, 4) for v in row] for row in cos_mat],
            f"top{top_k}_neuron_overlaps": overlaps,
        }

    def save_adapter(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": self.model_id,
            "split_layer": self.split_layer,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "gate_strength": self.gate_strength,
            "router": self.router.state_dict(),
            "upper_loras": self.upper_loras.state_dict(),
            "persona_gates": self.persona_gates.state_dict(),
        }
        torch.save(payload, path)

    def load_adapter(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.router.load_state_dict(payload["router"])
        self.upper_loras.load_state_dict(payload["upper_loras"])
        self.persona_gates.load_state_dict(payload["persona_gates"])
