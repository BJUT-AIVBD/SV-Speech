"""Grouped local self-attention on each frame (equations 11 and 13–18)."""

import math

from torch import nn

from nemo.collections.common.parts.grouped_qkv_projection import GroupedQKVProjection


class GroupedLocalSelfAttention(GroupedQKVProjection):
    """Attend within each feature group and fuse the group outputs."""

    def __init__(self, dim: int, num_groups: int):
        if dim < 1 or num_groups < 1 or dim % num_groups:
            raise ValueError('dim must be positive and divisible by num_groups')
        super().__init__(num_groups)
        self.num_groups = num_groups
        self.group_dim = dim // num_groups
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, time, dim = x.shape
        # Folding time into the batch ensures every projection and attention is frame-local.
        groups = x.reshape(batch * time, self.num_groups, self.group_dim)
        query, key, value = self.project_qkv(groups)
        scores = query.unsqueeze(-1) * key.unsqueeze(-2) / math.sqrt(self.group_dim)
        local = (scores.softmax(dim=-1) @ value.unsqueeze(-1)).squeeze(-1)
        return x + self.out_proj(local.reshape(batch, time, dim))
