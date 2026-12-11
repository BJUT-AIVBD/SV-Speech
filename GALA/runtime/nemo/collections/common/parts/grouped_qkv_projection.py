"""Group-local convolutional projections for GLSA (equations 13–15)."""

from torch import nn


class GroupedQKVProjection(nn.Module):
    """Project [frames, groups, coordinates] along the coordinate axis."""

    def __init__(self, num_groups: int):
        super().__init__()
        # groups=num_groups gives each group its own filter and keeps groups separate.
        self.q_conv = nn.Conv1d(num_groups, num_groups, 3, padding=1, groups=num_groups)
        self.k_conv = nn.Conv1d(num_groups, num_groups, 3, padding=1, groups=num_groups)
        self.v_conv = nn.Conv1d(num_groups, num_groups, 3, padding=1, groups=num_groups)

    def project_qkv(self, groups):
        return self.q_conv(groups), self.k_conv(groups), self.v_conv(groups)
