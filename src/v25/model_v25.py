"""TinyPersonaThinkerV25: ~1.0M-parameter white-box autonomous persona looped thinker.

Key architectural breakthroughs over v2.0 (fixing the Attention vs Gate tug-of-war):
  1. ~1.0M parameters (4.3x scale-up over v2.0's 233K): d_model=176, n_heads=4, d_ff=512,
     2-layer perception + shared looped thinking core (2 loops = 4 effective layers).
  2. Cross-Turn Mood Inertia (`MoodFusedPersonaRouter`):
     Blends prompt-perceived emotional evidence with persistent `prev_mood` via a learnable
     input-dependent gate (`mood_alpha`) — strong emotional cues (sarcasm, insults, joy)
     override prior mood, while neutral/ambiguous inputs inherit prior mood!
  3. Strong Persona FiLM (Scale + Shift) + Per-Persona MLP Circuit Gate (`4 x 512 = 2,048` params):
     Applied on EVERY thinking loop so the active persona decisively steers BOTH <THINK> and <REPLY>.
  4. Multi-turn stateful `MoodSession` helper that carries emotional momentum across turns!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.v2.persona_dataset import PERSONA_NAMES
from src.v2.persona_thinker import WhiteBoxCausalAttention
from src.v2.tokenizer import CharTokenizer


@dataclass
class V25Trace:
    persona_logits: torch.Tensor
    persona_probs: torch.Tensor
    active_persona_probs: torch.Tensor
    next_mood: torch.Tensor
    mood_inertia_weight: torch.Tensor      # [B, 1] how much prior mood influenced this turn
    router_token_weights: torch.Tensor
    mlp_gate: torch.Tensor
    loop_attn_probs: list[torch.Tensor] = field(default_factory=list)


@dataclass
class V25Output:
    lm_logits: torch.Tensor
    persona_logits: torch.Tensor
    persona_probs: torch.Tensor
    next_mood: torch.Tensor
    trace: V25Trace | None = None


class FiLMPersonaCausalBlock(nn.Module):
    """Causal Transformer block with Persona FiLM modulation + Per-Persona MLP Neuron Gate."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int = 160,
        dropout: float = 0.05,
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
        gen_mask: torch.Tensor | None = None,      # [B, T, 1] float
        film_gamma: torch.Tensor | None = None,    # [B, 1, D]
        film_beta: torch.Tensor | None = None,     # [B, 1, D]
        mlp_gate: torch.Tensor | None = None,      # [B, 1, d_ff]
        record_trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h_in = self.ln1(x)
        if film_gamma is not None and film_beta is not None and gen_mask is not None:
            # Apply Persona FiLM modulation specifically on generation/thinking tokens
            h_mod = h_in * (1.0 + film_gamma) + film_beta
            h_in = h_in * (1.0 - gen_mask) + h_mod * gen_mask

        attn_out, attn_probs = self.attn(h_in, record_trace=record_trace)
        x = x + self.drop(attn_out)

        h2 = self.ln2(x)
        hidden = F.gelu(self.fc1(h2))
        if mlp_gate is not None:
            if gen_mask is not None:
                eff_gate = (1.0 - gen_mask) + gen_mask * mlp_gate
                hidden = hidden * eff_gate
            else:
                hidden = hidden * mlp_gate
        mlp_out = self.fc2(self.drop(hidden))
        x = x + self.drop(mlp_out)
        return x, attn_probs


class MoodFusedPersonaRouter(nn.Module):
    """Autonomous router fusing prompt perception with cross-turn emotional inertia (`prev_mood`)."""

    def __init__(self, d_model: int, num_personas: int = 4) -> None:
        super().__init__()
        self.score_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.prompt_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_personas),
        )
        # Learnable input-dependent inertia gate: outputs high alpha on neutral inputs,
        # low alpha on strong emotional inputs (e.g., insults, joy, sarcasm)!
        self.inertia_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.mood_proj = nn.Linear(num_personas, num_personas)

    def forward(
        self,
        h: torch.Tensor,            # [B, T, D]
        prompt_mask: torch.Tensor,  # [B, T] bool
        prev_mood: torch.Tensor,    # [B, P] float distribution
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.score_proj(h).squeeze(-1)
        weights = F.softmax(raw.masked_fill(~prompt_mask, float("-inf")), dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # [B, D]

        prompt_logits = self.prompt_head(pooled)                # [B, P]
        alpha = torch.sigmoid(self.inertia_gate(pooled))        # [B, 1] in (0, 1)
        mood_logits = self.mood_proj(prev_mood)                 # [B, P]

        fused_logits = (1.0 - alpha) * prompt_logits + alpha * (4.0 * mood_logits)
        probs = F.softmax(fused_logits, dim=-1)
        return fused_logits, probs, weights, alpha


class TinyPersonaThinkerV25(nn.Module):
    """~1.0M-parameter white-box autonomous persona & mood-inertia looped thinker."""

    def __init__(
        self,
        vocab_size: int,
        num_personas: int = 4,
        d_model: int = 176,
        n_heads: int = 4,
        d_ff: int = 512,
        num_loops: int = 2,
        max_seq_len: int = 160,
        dropout: float = 0.06,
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

        # 2-layer perception stack (richer comprehension of sarcasm & conflicting memory!)
        self.percept_blocks = nn.ModuleList([
            FiLMPersonaCausalBlock(d_model, n_heads, d_ff // 2, max_seq_len=max_seq_len, dropout=dropout),
            FiLMPersonaCausalBlock(d_model, n_heads, d_ff // 2, max_seq_len=max_seq_len, dropout=dropout),
        ])

        # Autonomous Mood-Fused Persona Router
        self.router = MoodFusedPersonaRouter(d_model=d_model, num_personas=num_personas)

        # Strong Persona Circuit Modulators: FiLM (gamma + beta) + Per-Persona 512-Neuron Gate
        self.persona_film_gamma = nn.Parameter(torch.randn(num_personas, d_model) * 0.15)
        self.persona_film_beta = nn.Parameter(torch.randn(num_personas, d_model) * 0.25)
        self.persona_mlp_gates = nn.Parameter(torch.ones(num_personas, d_ff) + 0.20 * torch.randn(num_personas, d_ff))
        self.anchor_scale = nn.Parameter(torch.tensor(0.20))

        # Shared White-Box Looped Thinking Core (iterated `num_loops` times)
        self.think_block = FiLMPersonaCausalBlock(
            d_model, n_heads, d_ff, max_seq_len=max_seq_len, dropout=dropout
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,                               # [B, T]
        prompt_mask: torch.Tensor | None = None,               # [B, T] bool
        prev_mood: torch.Tensor | None = None,                 # [B, P] float
        override_persona_probs: torch.Tensor | None = None,    # [B, P] surgical steering
        record_trace: bool = False,
    ) -> V25Output:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if prompt_mask is None:
            prompt_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        if prev_mood is None:
            prev_mood = torch.full((bsz, self.num_personas), 1.0 / self.num_personas, device=device)

        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        h_p = self.emb_drop(self.tok_embed(input_ids) + self.pos_embed(pos))
        for blk in self.percept_blocks:
            h_p, _ = blk(h_p, record_trace=False)

        persona_logits, persona_probs, router_w, inertia_alpha = self.router(h_p, prompt_mask, prev_mood)
        active_probs = override_persona_probs if override_persona_probs is not None else persona_probs

        # Updated cross-turn mood state (70% current active emotion + 30% residual inertia)
        next_mood = 0.70 * active_probs + 0.30 * prev_mood

        gamma = torch.matmul(active_probs, self.persona_film_gamma).unsqueeze(1)  # [B, 1, D]
        beta = torch.matmul(active_probs, self.persona_film_beta).unsqueeze(1)    # [B, 1, D]
        mlp_gate = torch.matmul(active_probs, self.persona_mlp_gates).unsqueeze(1)  # [B, 1, d_ff]

        # Generation mask: True from the final prompt token (<THINK>) onward
        prompt_lens = prompt_mask.long().sum(dim=1).clamp(min=1)
        gen_mask_bool = (~prompt_mask).clone()
        gen_mask_bool[torch.arange(bsz, device=device), prompt_lens - 1] = True
        gen_mask = gen_mask_bool.unsqueeze(-1).to(h_p.dtype)  # [B, T, 1]

        # Inject strong persona conditioning at start of thinking stream
        h = h_p + beta * gen_mask
        loop_attns: list[torch.Tensor] = []
        for loop_idx in range(self.num_loops):
            if loop_idx > 0:
                h = h + self.anchor_scale * h_p
            h, attn_p = self.think_block(
                h,
                gen_mask=gen_mask,
                film_gamma=gamma,
                film_beta=beta,
                mlp_gate=mlp_gate,
                record_trace=record_trace,
            )
            if record_trace and attn_p is not None:
                loop_attns.append(attn_p)

        lm_logits = self.lm_head(self.ln_f(h))

        trace = None
        if record_trace:
            trace = V25Trace(
                persona_logits=persona_logits.detach(),
                persona_probs=persona_probs.detach(),
                active_persona_probs=active_probs.detach(),
                next_mood=next_mood.detach(),
                mood_inertia_weight=inertia_alpha.detach(),
                router_token_weights=router_w.detach(),
                mlp_gate=mlp_gate.squeeze(1).detach(),
                loop_attn_probs=loop_attns,
            )

        return V25Output(
            lm_logits=lm_logits,
            persona_logits=persona_logits,
            persona_probs=persona_probs,
            next_mood=next_mood,
            trace=trace,
        )

    @torch.no_grad()
    def generate_with_trace(
        self,
        tokenizer: CharTokenizer,
        user_text: str,
        memory_text: str = "无",
        prev_mood: list[float] | None = None,
        override_persona_id: int | None = None,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        self.eval()
        device = next(self.parameters()).device

        prompt_str = f"<MEM>{memory_text}</MEM><USR>{user_text}</USR><THINK>"
        prompt_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
        prompt_len = len(prompt_ids)
        seq = list(prompt_ids)

        pm_tensor = (
            torch.tensor([prev_mood], dtype=torch.float32, device=device)
            if prev_mood is not None
            else torch.full((1, self.num_personas), 1.0 / self.num_personas, device=device)
        )
        override_tensor = None
        if override_persona_id is not None:
            override_tensor = torch.zeros((1, self.num_personas), device=device)
            override_tensor[0, int(override_persona_id)] = 1.0

        inp0 = torch.tensor([seq], dtype=torch.long, device=device)
        pmask0 = torch.ones((1, prompt_len), dtype=torch.bool, device=device)
        out0 = self.forward(
            inp0, prompt_mask=pmask0, prev_mood=pm_tensor,
            override_persona_probs=override_tensor, record_trace=True,
        )
        assert out0.trace is not None

        auto_probs = out0.trace.persona_probs[0].cpu().tolist()
        active_probs = out0.trace.active_persona_probs[0].cpu().tolist()
        next_mood_list = [round(float(x), 4) for x in out0.trace.next_mood[0].cpu().tolist()]
        inertia_alpha = round(float(out0.trace.mood_inertia_weight[0, 0].item()), 4)

        next_tok = int(out0.lm_logits[0, -1].argmax(dim=-1).item())
        generated_ids = [next_tok]
        seq.append(next_tok)

        for _ in range(max_new_tokens - 1):
            if next_tok in (tokenizer.eos_id, tokenizer.reply_end_id) or len(seq) >= self.max_seq_len:
                break
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            pmask = torch.zeros((1, len(seq)), dtype=torch.bool, device=device)
            pmask[0, :prompt_len] = True
            out = self.forward(
                inp, prompt_mask=pmask, prev_mood=pm_tensor,
                override_persona_probs=override_tensor, record_trace=False,
            )
            next_tok = int(out.lm_logits[0, -1].argmax(dim=-1).item())
            generated_ids.append(next_tok)
            seq.append(next_tok)

        raw_gen = tokenizer.decode(generated_ids, skip_special=True)
        think_text, reply_text = "", ""
        if "</THINK>" in raw_gen:
            t_part, rest = raw_gen.split("</THINK>", 1)
            think_text = t_part.strip()
            if "<REPLY>" in rest:
                reply_text = rest.split("<REPLY>", 1)[1].split("</REPLY>", 1)[0].strip()
            else:
                reply_text = rest.replace("</REPLY>", "").strip()
        else:
            think_text = raw_gen.strip()

        auto_pid = int(max(range(len(auto_probs)), key=lambda i: auto_probs[i]))
        act_pid = int(max(range(len(active_probs)), key=lambda i: active_probs[i]))

        return {
            "user_text": user_text,
            "memory_text": memory_text,
            "autonomous_persona_id": auto_pid,
            "autonomous_persona": PERSONA_NAMES[auto_pid],
            "autonomous_probs": {PERSONA_NAMES[i]: round(float(p), 4) for i, p in enumerate(auto_probs)},
            "active_persona": PERSONA_NAMES[act_pid],
            "mood_inertia_alpha": inertia_alpha,
            "next_mood": next_mood_list,
            "steered": override_persona_id is not None,
            "think_text": think_text,
            "reply_text": reply_text,
            "raw_generated": raw_gen,
        }
