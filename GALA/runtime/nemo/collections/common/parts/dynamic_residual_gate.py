"""Frame-wise dynamic residual coefficient (equations 3–4)."""

import math

import torch
from torch import nn


class DynamicResidualGate(nn.Linear):
    """Predict a scalar coefficient from encoder features and enhanced latent features."""

    def __init__(self, in_features: int, dim: int):
        super().__init__(in_features + dim, 1)
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(0.1 / 0.9))

    def forward(self, encoder_features, latent_features):
        features = torch.cat((encoder_features, latent_features), dim=-1)
        return super().forward(features).sigmoid()
