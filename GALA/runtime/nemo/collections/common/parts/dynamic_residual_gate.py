"""Frame-wise dynamic residual coefficient (equations 3–4)."""

import math

import torch
from torch import nn


class DynamicResidualGate(nn.Linear):
   

    def __init__(self, dim: int):
        super().__init__(2 * dim, 1)
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(0.1 / 0.9))

    def forward(self, ctgm_output, glsa_output):
        features = torch.cat((ctgm_output, glsa_output), dim=-1)
        return super().forward(features).sigmoid()
