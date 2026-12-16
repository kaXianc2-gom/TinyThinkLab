"""Hand-written white-box autonomous persona looped thinking model (TinyThinkLab v2.0).

Architecture:
  1. Token + Positional Embeddings (weight-tied with LM head).
  2. Lightweight Causal Perception Block (`percept_block`) reading the input sequence.
  3. `AutonomousPersonaRouter`:
     - Strictly attends ONLY over the prompt tokens (<MEM>...</MEM><USR>...</USR><THINK>).
     - Autonomously infers a continuous 4-way persona/emotion distribution `persona_probs`
       WITHOUT any external mode label at inference time.
     - Exposes `router_token_weights` showing which exact user characters triggered the emotion.
  4. `PersonaGatedCausalBlock` (shared white-box causal block looped `num_loops` times):
     - Every loop's MLP hidden neurons are modulated by `gate = active_probs @ persona_mlp_gates`
       (direct evolution of v1.0 Stage 5's Circuit Gate, now self-driven by autonomous persona!).
     - Built-in white-box hooks: `override_persona_probs` (surgical Persona Steering),
       `ablate_neurons`, and per-loop attention + gated-neuron tracing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.v2.persona_dataset import PERSONA_NAMES
from src.v2.tokenizer import CharTokenizer


@dataclass
class PersonaThinkerTrace:
    """White-box telemetry captured during a forward pass."""

    persona_logits: torch.Tensor              # [B, P]
    persona_probs: torch.Tensor               # [B, P] (autonomous decision)
    active_persona_probs: torch.Tensor        # [B, P] (equals override if steered)
    router_token_weights: torch.Tensor        # [B, T] (which prompt chars drove the persona)
    mlp_gate: torch.Tensor                    # [B, d_ff] (active neuron gate vector)
    loop_attn_probs: list[torch.Tensor] = field(default_factory=list)   # list of [B, H, T, T]
    loop_mlp_hidden: list[torch.Tensor] = field(default_factory=list)   # list of [B, T, d_ff]


@dataclass
class PersonaThinkerOutput:
    lm_logits: torch.Tensor                   # [B, T, vocab_size]
    persona_logits: torch.Tensor              # [B, P]
    persona_probs: torch.Tensor               # [B, P]
    trace: PersonaThinkerTrace | None = None


class WhiteBoxCausalAttention(nn.Module):
    """Explicit causal multi-head self-attention with white-box attention weight tracing."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 160, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        record_trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        causal = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_probs = F.softmax(scores, dim=-1)
        attn_used = self.drop(attn_probs)

        head_out = torch.matmul(attn_used, v)
        concat = head_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.w_o(concat)
        return out, (attn_probs.detach() if record_trace else None)


class PersonaGatedCausalBlock(nn.Module):
    """Reusable causal Transformer block whose MLP neurons are gated by autonomous persona."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int = 160,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = WhiteBoxCausalAttention(d_model, n_heads, max_seq_len=max_seq_len, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mlp_gate: torch.Tensor | None = None,  # [B, 1, d_ff]
        ablate_neurons: set[int] | None = None,
        record_trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        attn_out, attn_probs = self.attn(self.ln1(x), record_trace=record_trace)
        x = x + self.drop(attn_out)

        hidden = F.gelu(self.fc1(self.ln2(x)))  # [B, T, d_ff]
        if mlp_gate is not None:
            hidden = hidden * mlp_gate
        if ablate_neurons:
            hidden = hidden.clone()
            idx = sorted(ablate_neurons)
            hidden[:, :, idx] = 0.0

        mlp_out = self.fc2(self.drop(hidden))
        x = x + self.drop(mlp_out)
        return x, attn_probs, (hidden.detach() if record_trace else None)


class AutonomousPersonaRouter(nn.Module):
    """Attention-pooling router reading ONLY the prompt prefix to self-determine persona/emotion."""

    def __init__(self, d_model: int, num_personas: int = 4) -> None:
        super().__init__()
        self.score_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_personas),
        )

    def forward(
        self,
        h: torch.Tensor,             # [B, T, D]
        prompt_mask: torch.Tensor,   # [B, T] bool (True only on prompt prefix)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_scores = self.score_proj(h).squeeze(-1)  # [B, T]
        masked_scores = raw_scores.masked_fill(~prompt_mask, float("-inf"))
        token_weights = F.softmax(masked_scores, dim=-1)  # [B, T]
        pooled = torch.bmm(token_weights.unsqueeze(1), h).squeeze(1)  # [B, D]
        persona_logits = self.classifier(pooled)  # [B, P]
        persona_probs = F.softmax(persona_logits, dim=-1)
        return persona_logits, persona_probs, token_weights


class TinyPersonaThinker(nn.Module):
    """White-box autonomous persona & looped-thinking Chinese text model (~200K params)."""

    def __init__(
        self,
        vocab_size: int,
        num_personas: int = 4,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 256,
        num_loops: int = 3,
        max_seq_len: int = 160,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_personas = num_personas
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.num_loops = num_loops
        self.max_seq_len = max_seq_len

        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        # Stage 1: Lightweight causal perception layer (reads user text & external memory)
        self.percept_block = PersonaGatedCausalBlock(
            d_model=d_model, n_heads=n_heads, d_ff=d_ff // 2, max_seq_len=max_seq_len, dropout=dropout
        )

        # Stage 2: Autonomous Persona/Emotion Router (strictly prompt-only)
        self.persona_router = AutonomousPersonaRouter(d_model=d_model, num_personas=num_personas)

        # Stage 3: Persona-driven Circuit Gate + Persona State Vector
        # Initialize per-persona MLP gates around 1.0 with slight distinct specialization
        self.persona_mlp_gates = nn.Parameter(torch.ones(num_personas, d_ff) + 0.15 * torch.randn(num_personas, d_ff))
        self.persona_state_embed = nn.Parameter(torch.randn(num_personas, d_model) * 0.15)
        self.anchor_scale = nn.Parameter(torch.tensor(0.25))

        # Stage 4: Shared White-Box Looped Thinking Core (iterated `num_loops` times)
        self.think_block = PersonaGatedCausalBlock(
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, max_seq_len=max_seq_len, dropout=dropout
        )

        self.ln_f = nn.LayerNorm(d_model)
        # Weight-tied output head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,                               # [B, T]
        prompt_mask: torch.Tensor | None = None,               # [B, T] bool
        override_persona_probs: torch.Tensor | None = None,    # [B, P] surgical Persona Steering
        ablate_neurons: set[int] | None = None,
        record_trace: bool = False,
    ) -> PersonaThinkerOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")
        if prompt_mask is None:
            prompt_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        x0 = self.emb_drop(self.tok_embed(input_ids) + self.pos_embed(pos))

        # 1. Perception pass over prompt + prefix
        h_percept, _, _ = self.percept_block(x0, mlp_gate=None, record_trace=False)

        # 2. Autonomous Persona Self-Determination (from prompt prefix ONLY!)
        persona_logits, persona_probs, router_weights = self.persona_router(h_percept, prompt_mask)
        active_probs = override_persona_probs if override_persona_probs is not None else persona_probs

        # 3. Compute active circuit gate [B, 1, d_ff] & persona state bias [B, 1, D]
        mlp_gate = torch.matmul(active_probs, self.persona_mlp_gates).unsqueeze(1)
        persona_bias = torch.matmul(active_probs, self.persona_state_embed).unsqueeze(1)

        # Inject persona state bias ONLY on thinking/generation positions (>= prompt_end - 1)
        # Wait: injecting on the last prompt token (<THINK>) and all subsequent generated tokens
        # ensures the prompt perception stays clean while every generated thought & reply token
        # feels the autonomous persona circuit!
        gen_mask = ~prompt_mask
        # Also include the final True token of prompt_mask (<THINK>) so its next-token prediction uses persona_bias
        prompt_lens = prompt_mask.long().sum(dim=1).clamp(min=1)
        last_prompt_idx = prompt_lens - 1
        gen_mask = gen_mask.clone()
        gen_mask[torch.arange(bsz, device=device), last_prompt_idx] = True

        h = h_percept + persona_bias * gen_mask.unsqueeze(-1).to(h_percept.dtype)

        # 4. Looped White-Box Thinking Core
        loop_attns: list[torch.Tensor] = []
        loop_mlps: list[torch.Tensor] = []
        for loop_idx in range(self.num_loops):
            if loop_idx > 0:
                h = h + self.anchor_scale * h_percept
            h, attn_p, mlp_h = self.think_block(
                h,
                mlp_gate=mlp_gate,
                ablate_neurons=ablate_neurons,
                record_trace=record_trace,
            )
            if record_trace and attn_p is not None and mlp_h is not None:
                loop_attns.append(attn_p)
                loop_mlps.append(mlp_h)

        lm_logits = self.lm_head(self.ln_f(h))

        trace = None
        if record_trace:
            trace = PersonaThinkerTrace(
                persona_logits=persona_logits.detach(),
                persona_probs=persona_probs.detach(),
                active_persona_probs=active_probs.detach(),
                router_token_weights=router_weights.detach(),
                mlp_gate=mlp_gate.squeeze(1).detach(),
                loop_attn_probs=loop_attns,
                loop_mlp_hidden=loop_mlps,
            )

        return PersonaThinkerOutput(
            lm_logits=lm_logits,
            persona_logits=persona_logits,
            persona_probs=persona_probs,
            trace=trace,
        )

    @torch.no_grad()
    def generate_with_trace(
        self,
        tokenizer: CharTokenizer,
        user_text: str,
        memory_text: str = "无",
        override_persona_id: int | None = None,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        """Autoregressively generate <THINK>...</THINK><REPLY>...</REPLY> with full white-box readout."""
        self.eval()
        device = next(self.parameters()).device

        prompt_str = f"<MEM>{memory_text}</MEM><USR>{user_text}</USR><THINK>"
        prompt_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
        prompt_len = len(prompt_ids)
        seq = list(prompt_ids)

        override_tensor: torch.Tensor | None = None
        if override_persona_id is not None:
            override_tensor = torch.zeros((1, self.num_personas), device=device)
            override_tensor[0, int(override_persona_id)] = 1.0

        # Initial forward on prompt to capture exact autonomous persona decision & router character weights
        inp0 = torch.tensor([seq], dtype=torch.long, device=device)
        pmask0 = torch.ones((1, prompt_len), dtype=torch.bool, device=device)
        out0 = self.forward(
            inp0,
            prompt_mask=pmask0,
            override_persona_probs=override_tensor,
            record_trace=True,
        )
        assert out0.trace is not None

        auto_probs = out0.trace.persona_probs[0].cpu().tolist()
        active_probs = out0.trace.active_persona_probs[0].cpu().tolist()
        router_w = out0.trace.router_token_weights[0].cpu().tolist()
        gate_vec = out0.trace.mlp_gate[0].cpu()

        # Identify top prompt characters that triggered the autonomous persona
        prompt_tokens = [tokenizer.itos[i] for i in prompt_ids]
        char_weights = [
            (tok, round(float(w), 4))
            for tok, w in zip(prompt_tokens, router_w)
            if not tok.startswith("<")
        ]
        char_weights.sort(key=lambda pair: pair[1], reverse=True)
        top_trigger_chars = char_weights[:6]

        # Greedy decoding loop (deterministic, reproducible)
        next_tok = int(out0.lm_logits[0, -1].argmax(dim=-1).item())
        generated_ids: list[int] = [next_tok]
        seq.append(next_tok)

        for _ in range(max_new_tokens - 1):
            if next_tok == tokenizer.eos_id or len(seq) >= self.max_seq_len:
                break
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            pmask = torch.zeros((1, len(seq)), dtype=torch.bool, device=device)
            pmask[0, :prompt_len] = True
            out = self.forward(
                inp,
                prompt_mask=pmask,
                override_persona_probs=override_tensor,
                record_trace=False,
            )
            next_tok = int(out.lm_logits[0, -1].argmax(dim=-1).item())
            generated_ids.append(next_tok)
            seq.append(next_tok)

        # Final traced forward on full sequence to inspect memory attention during generation
        inp_full = torch.tensor([seq[:-1] if len(seq) > self.max_seq_len else seq], dtype=torch.long, device=device)
        pmask_full = torch.zeros((1, inp_full.shape[1]), dtype=torch.bool, device=device)
        pmask_full[0, :prompt_len] = True
        out_full = self.forward(
            inp_full,
            prompt_mask=pmask_full,
            override_persona_probs=override_tensor,
            record_trace=True,
        )
        assert out_full.trace is not None

        # Compute mean attention from generated tokens back onto <MEM> span
        mem_attn_score = 0.0
        if tokenizer.mem_start_id in prompt_ids and tokenizer.mem_end_id in prompt_ids:
            ms = prompt_ids.index(tokenizer.mem_start_id) + 1
            me = prompt_ids.index(tokenizer.mem_end_id)
            if me > ms and inp_full.shape[1] > prompt_len:
                # Last loop's attention: [1, H, T, T]
                last_attn = out_full.trace.loop_attn_probs[-1][0]  # [H, T, T]
                gen_to_mem = last_attn[:, prompt_len:, ms:me].sum(dim=-1).mean()
                mem_attn_score = round(float(gen_to_mem.item()), 4)

        raw_gen = tokenizer.decode(generated_ids, skip_special=True)
        think_text = ""
        reply_text = ""
        if "</THINK>" in raw_gen:
            t_part, rest = raw_gen.split("</THINK>", 1)
            think_text = t_part.strip()
            if "<REPLY>" in rest:
                r_part = rest.split("<REPLY>", 1)[1]
                reply_text = r_part.split("</REPLY>", 1)[0].strip()
            else:
                reply_text = rest.replace("</REPLY>", "").strip()
        else:
            think_text = raw_gen.strip()

        top_gate_neurons = torch.topk(gate_vec.abs(), k=min(8, gate_vec.numel())).indices.tolist()

        return {
            "user_text": user_text,
            "memory_text": memory_text,
            "autonomous_persona_id": int(np.argmax(auto_probs)) if "np" in globals() else int(max(range(len(auto_probs)), key=lambda i: auto_probs[i])),
            "autonomous_persona": PERSONA_NAMES[int(max(range(len(auto_probs)), key=lambda i: auto_probs[i]))],
            "autonomous_probs": {PERSONA_NAMES[i]: round(float(p), 4) for i, p in enumerate(auto_probs)},
            "active_persona": PERSONA_NAMES[int(max(range(len(active_probs)), key=lambda i: active_probs[i]))],
            "steered": override_persona_id is not None,
            "top_trigger_chars": top_trigger_chars,
            "mem_attention_score": mem_attn_score,
            "top_active_gate_neurons": top_gate_neurons,
            "think_text": think_text,
            "reply_text": reply_text,
            "raw_generated": raw_gen,
        }
