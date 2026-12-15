"""Hand-written white-box tiny looped thinking model and single-pass baseline.

Design principles:
1. Zero black-box layers: attention heads and MLP neurons are implemented explicitly so
   every intermediate activation can be recorded, attributed, ablated, or patched.
2. Looped latent reasoning with static-context anchoring:
   - Rule table slots [0..V-1] and the [MODE] token at position V remain anchored across loops.
   - The working-memory [STATE] token at position V+1 is updated recurrently across K steps,
     allowing the same ~35K-parameter block to "think" for arbitrary depth K.
3. Built-in causal intervention hooks (CircuitIntervention) for Stage 3 & Stage 4:
   - Zero/mean-ablate specific attention heads or MLP neurons (globally or at specific steps).
   - Patch activations from a clean run into a corrupted run (Activation Patching).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StepTrace:
    """Recorded white-box activations for a single thinking step (detached by default)."""

    step: int
    attn_probs: torch.Tensor       # [B, H, L, L]
    head_outputs: torch.Tensor     # [B, H, L, d_head] (before W_o projection)
    head_contribs: torch.Tensor    # [B, H, L, d_model] (individual head contribution after W_o slice)
    mlp_hidden: torch.Tensor       # [B, L, d_ff] (post-activation MLP neuron values)
    state_before: torch.Tensor     # [B, d_model]
    state_after: torch.Tensor      # [B, d_model]
    step_logits: torch.Tensor      # [B, V]


@dataclass
class CircuitIntervention:
    """Specification for causal ablation or activation patching during a forward pass.

    - ablate_heads: set of head indices to replace with `head_fill` (0.0 by default)
    - ablate_neurons: set of MLP hidden neuron indices to replace with `neuron_fill` (0.0 by default)
    - active_steps: optional set of 1-indexed thinking steps to apply the intervention;
      None means apply at every thinking step.
    - patch_head_outputs: dict[step -> dict[head_idx -> Tensor[B, L, d_head]]] for activation patching.
    - patch_mlp_hidden: dict[step -> Tensor[B, L, d_ff]] (combined with patch_neurons) for neuron patching.
    - patch_neurons: optional set of neuron indices to patch (None = patch all neurons in tensor).
    - patch_state_after: dict[step -> Tensor[B, d_model]] to directly patch the working state after step t.
    """

    ablate_heads: set[int] = field(default_factory=set)
    ablate_neurons: set[int] = field(default_factory=set)
    head_fill: torch.Tensor | None = None      # optional [H, L, d_head] or [H, d_head] mean baseline
    neuron_fill: torch.Tensor | None = None    # optional [d_ff] mean baseline
    active_steps: set[int] | None = None
    patch_head_outputs: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    patch_mlp_hidden: dict[int, torch.Tensor] = field(default_factory=dict)
    patch_neurons: set[int] | None = None
    patch_state_after: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass
class ThinkerOutput:
    """Structured output returned by TinyLoopedThinker."""

    final_logits: torch.Tensor        # [B, V] logits at each sample's target step (or max step)
    step_logits: torch.Tensor         # [B, K, V] logits decoded at every thinking step 1..K
    final_state: torch.Tensor         # [B, d_model]
    traces: list[StepTrace] = field(default_factory=list)


class WhiteBoxMultiHeadAttention(nn.Module):
    """Explicit multi-head self-attention exposing per-head probabilities, outputs, and hooks."""

    def __init__(self, d_model: int, n_heads: int) -> None:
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

    def forward(
        self,
        x: torch.Tensor,
        step: int = 1,
        intervention: CircuitIntervention | None = None,
        record_trace: bool = False,
        retain_grad_traces: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, Dh]
        k = self.w_k(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, L, L]
        attn_probs = F.softmax(scores, dim=-1)
        head_out = torch.matmul(attn_probs, v)  # [B, H, L, Dh]

        # Apply head-level causal interventions if requested
        if intervention is not None:
            step_active = intervention.active_steps is None or step in intervention.active_steps
            if step_active and intervention.ablate_heads:
                head_out = head_out.clone()
                for h_idx in intervention.ablate_heads:
                    if intervention.head_fill is not None:
                        fill = intervention.head_fill[h_idx]
                        head_out[:, h_idx, :, :] = fill
                    else:
                        head_out[:, h_idx, :, :] = 0.0
            if step in intervention.patch_head_outputs:
                head_out = head_out.clone()
                for h_idx, patched in intervention.patch_head_outputs[step].items():
                    head_out[:, h_idx, :, :] = patched

        # Decompose output projection per head: w_o.weight has shape [d_model, d_model]
        # Slice for head h is w_o.weight[:, h*Dh:(h+1)*Dh]^T of shape [Dh, d_model]
        if record_trace:
            w_o_heads = self.w_o.weight.view(self.d_model, self.n_heads, self.d_head)
            # [B, H, L, Dh] x [D, H, Dh] -> [B, H, L, D]
            head_contribs = torch.einsum("bhld,ohd->bhlo", head_out, w_o_heads)
            out = head_contribs.sum(dim=1)
            if retain_grad_traces:
                head_out.retain_grad()
                head_contribs.retain_grad()
                return out, attn_probs, head_out, head_contribs
            return out, attn_probs.detach(), head_out.detach(), head_contribs.detach()

        concat = head_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.w_o(concat)
        return out, None, None, None


class WhiteBoxMLP(nn.Module):
    """Explicit 2-layer MLP exposing individual hidden neuron activations and hooks."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(
        self,
        x: torch.Tensor,
        step: int = 1,
        intervention: CircuitIntervention | None = None,
        record_trace: bool = False,
        retain_grad_traces: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = F.gelu(self.fc1(x))  # [B, L, d_ff]

        if intervention is not None:
            step_active = intervention.active_steps is None or step in intervention.active_steps
            if step_active and intervention.ablate_neurons:
                hidden = hidden.clone()
                idx = sorted(intervention.ablate_neurons)
                if intervention.neuron_fill is not None:
                    hidden[:, :, idx] = intervention.neuron_fill[idx]
                else:
                    hidden[:, :, idx] = 0.0
            if step in intervention.patch_mlp_hidden:
                hidden = hidden.clone()
                patched = intervention.patch_mlp_hidden[step]
                if intervention.patch_neurons is None:
                    hidden = patched
                else:
                    idx = sorted(intervention.patch_neurons)
                    hidden[:, :, idx] = patched[:, :, idx]

        out = self.fc2(hidden)

        if not record_trace:
            return out, None
        if retain_grad_traces:
            hidden.retain_grad()
            return out, hidden
        return out, hidden.detach()


class WhiteBoxThinkingBlock(nn.Module):
    """Single reusable Transformer reasoning block with Pre-LN and white-box tracing."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = WhiteBoxMultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = WhiteBoxMLP(d_model=d_model, d_ff=d_ff)

    def forward(
        self,
        x: torch.Tensor,
        step: int = 1,
        intervention: CircuitIntervention | None = None,
        record_trace: bool = False,
        retain_grad_traces: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        attn_out, attn_probs, head_out, head_contribs = self.attn(
            self.ln1(x),
            step=step,
            intervention=intervention,
            record_trace=record_trace,
            retain_grad_traces=retain_grad_traces,
        )
        x = x + attn_out

        mlp_out, mlp_hidden = self.mlp(
            self.ln2(x),
            step=step,
            intervention=intervention,
            record_trace=record_trace,
            retain_grad_traces=retain_grad_traces,
        )
        x = x + mlp_out

        trace_dict = {
            "attn_probs": attn_probs,
            "head_outputs": head_out,
            "head_contribs": head_contribs,
            "mlp_hidden": mlp_hidden,
        }
        return x, trace_dict


class TinyLoopedThinker(nn.Module):
    """White-box tiny looped Transformer that thinks iteratively in latent space.

    Token sequence layout (length L = num_nodes + 2):
      - [0 .. V-1] : Rule table slots (static problem specification: key_i -> table[i])
      - [V]        : Mode token (static instruction: which rule variant to execute)
      - [V+1]      : Working-memory [STATE] register (updated recurrently every loop step)
    """

    def __init__(
        self,
        num_nodes: int = 8,
        num_modes: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        update_mode: Literal["residual_norm", "direct_norm"] = "residual_norm",
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.num_modes = num_modes
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.update_mode = update_mode

        # Shared node value embeddings (used for rule target values and initial state)
        self.node_embed = nn.Embedding(num_nodes, d_model)
        # Slot/key positional embeddings for rule table positions 0..V-1
        self.slot_embed = nn.Embedding(num_nodes, d_model)
        # Mode instruction embedding
        self.mode_embed = nn.Embedding(num_modes, d_model)
        # Learned role embedding for the working-memory [STATE] register
        self.state_role_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Single reusable reasoning block (looped K times!)
        self.think_block = WhiteBoxThinkingBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)
        # Normalization keeps the recurrent working state bounded for arbitrary loop depth K
        self.state_norm = nn.LayerNorm(d_model)
        # Shared readout head: decodes the latent state into a node distribution at ANY step
        self.readout = nn.Linear(d_model, num_nodes)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_context(
        self,
        table: torch.Tensor,  # [B, V]
        mode: torch.Tensor,   # [B]
    ) -> torch.Tensor:
        """Build static problem context tokens of shape [B, V + 1, d_model]."""
        bsz, v = table.shape
        if v != self.num_nodes:
            raise ValueError(f"Expected table with {self.num_nodes} nodes, got {v}")
        slot_ids = torch.arange(v, device=table.device).unsqueeze(0).expand(bsz, v)
        rule_tokens = self.node_embed(table) + self.slot_embed(slot_ids)  # [B, V, D]
        mode_token = self.mode_embed(mode).unsqueeze(1)                   # [B, 1, D]
        return torch.cat([rule_tokens, mode_token], dim=1)                # [B, V+1, D]

    def encode_initial_state(self, start: torch.Tensor) -> torch.Tensor:
        """Build initial working-memory token of shape [B, 1, d_model]."""
        init = self.node_embed(start).unsqueeze(1) + self.state_role_embed
        return self.state_norm(init)

    def forward(
        self,
        table: torch.Tensor,                 # [B, V]
        start: torch.Tensor,                 # [B]
        num_steps: int | torch.Tensor,       # int K or per-sample hop counts [B]
        mode: torch.Tensor | None = None,    # [B]
        intervention: CircuitIntervention | None = None,
        record_trace: bool = False,
        retain_grad_traces: bool = False,
    ) -> ThinkerOutput:
        bsz = table.shape[0]
        device = table.device
        if mode is None:
            mode = torch.zeros(bsz, dtype=torch.long, device=device)

        if isinstance(num_steps, int):
            max_steps = num_steps
            gather_steps = torch.full((bsz,), num_steps, dtype=torch.long, device=device)
        else:
            gather_steps = num_steps.to(device=device, dtype=torch.long)
            max_steps = int(gather_steps.max().item())
        if max_steps < 1:
            raise ValueError("num_steps must be >= 1")

        context_tokens = self.encode_context(table, mode)  # [B, V+1, D]
        h_state = self.encode_initial_state(start)         # [B, 1, D]

        step_logits_list: list[torch.Tensor] = []
        state_history: list[torch.Tensor] = []
        traces: list[StepTrace] = []

        for step in range(1, max_steps + 1):
            state_before = h_state.squeeze(1)  # [B, D]
            seq = torch.cat([context_tokens, h_state], dim=1)  # [B, V+2, D]

            seq_out, td = self.think_block(
                seq,
                step=step,
                intervention=intervention,
                record_trace=record_trace,
                retain_grad_traces=retain_grad_traces,
            )

            next_raw = seq_out[:, -1:, :]  # [B, 1, D]
            if self.update_mode == "residual_norm":
                h_state = self.state_norm(next_raw)
            else:
                h_state = self.state_norm(next_raw - h_state)

            if intervention is not None and step in intervention.patch_state_after:
                h_state = intervention.patch_state_after[step].unsqueeze(1)

            state_after = h_state.squeeze(1)          # [B, D]
            logits_t = self.readout(state_after)      # [B, V]
            step_logits_list.append(logits_t)
            state_history.append(state_after)

            if record_trace:
                traces.append(
                    StepTrace(
                        step=step,
                        attn_probs=td["attn_probs"],
                        head_outputs=td["head_outputs"],
                        head_contribs=td["head_contribs"],
                        mlp_hidden=td["mlp_hidden"],
                        state_before=state_before if retain_grad_traces else state_before.detach(),
                        state_after=state_after if retain_grad_traces else state_after.detach(),
                        step_logits=logits_t if retain_grad_traces else logits_t.detach(),
                    )
                )

        step_logits = torch.stack(step_logits_list, dim=1)  # [B, K, V]
        states_all = torch.stack(state_history, dim=1)      # [B, K, D]

        batch_idx = torch.arange(bsz, device=device)
        target_idx = gather_steps - 1
        final_logits = step_logits[batch_idx, target_idx]   # [B, V]
        final_state = states_all[batch_idx, target_idx]     # [B, D]

        return ThinkerOutput(
            final_logits=final_logits,
            step_logits=step_logits,
            final_state=final_state,
            traces=traces,
        )


class TinySinglePassBaseline(nn.Module):
    """Non-looped baseline of comparable (or deeper) parameter budget.

    Receives the requested hop count `hops` explicitly as an input token and runs
    a fixed number of non-looped Transformer layers (default: 1 layer = same param count,
    or 4 layers = 4x param count) without recurrent latent thinking.
    """

    def __init__(
        self,
        num_nodes: int = 8,
        num_modes: int = 4,
        max_hops_embed: int = 16,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.d_model = d_model
        self.max_hops_embed = max_hops_embed

        self.node_embed = nn.Embedding(num_nodes, d_model)
        self.slot_embed = nn.Embedding(num_nodes, d_model)
        self.mode_embed = nn.Embedding(num_modes, d_model)
        self.hop_embed = nn.Embedding(max_hops_embed + 1, d_model)
        self.state_role_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [WhiteBoxThinkingBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, num_nodes)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        table: torch.Tensor,            # [B, V]
        start: torch.Tensor,            # [B]
        hops: torch.Tensor,             # [B]
        mode: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, v = table.shape
        device = table.device
        if mode is None:
            mode = torch.zeros(bsz, dtype=torch.long, device=device)

        slot_ids = torch.arange(v, device=device).unsqueeze(0).expand(bsz, v)
        rule_tokens = self.node_embed(table) + self.slot_embed(slot_ids)
        mode_token = self.mode_embed(mode).unsqueeze(1)
        clamped_hops = hops.clamp(0, self.max_hops_embed)
        hop_token = self.hop_embed(clamped_hops).unsqueeze(1)
        state_token = self.node_embed(start).unsqueeze(1) + self.state_role_embed

        x = torch.cat([rule_tokens, mode_token, hop_token, state_token], dim=1)
        for blk in self.blocks:
            x, _ = blk(x)
        h = self.final_norm(x[:, -1, :])
        return self.readout(h)
