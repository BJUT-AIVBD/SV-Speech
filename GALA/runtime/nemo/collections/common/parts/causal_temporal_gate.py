"""Causal temporal gating and state update (equations 5–10)."""

import torch
from torch import nn


class CausalTemporalGate(nn.Module):
    """Apply the reset gate before projecting the history for the candidate state."""

    def __init__(self, dim: int):
        super().__init__()
        self.hidden_size = dim
        self.input_proj = nn.Linear(dim, 3 * dim)
        self.history_gates = nn.Linear(dim, 2 * dim, bias=False)
        self.history_candidate = nn.Linear(dim, dim, bias=False)

    def forward(self, x, initial=None):
        state = x.new_zeros(x.size(0), self.hidden_size) if initial is None else initial.squeeze(0)
        outputs = []
        for frame in self.input_proj(x).unbind(dim=1):
            update, reset, candidate = frame.chunk(3, dim=-1)
            history_update, history_reset = self.history_gates(state).chunk(2, dim=-1)
            update = (update + history_update).sigmoid()
            reset = (reset + history_reset).sigmoid()
            candidate = (candidate + self.history_candidate(reset * state)).tanh()
            state = (1 - update) * state + update * candidate
            outputs.append(state)
        return torch.stack(outputs, dim=1), state.unsqueeze(0)
