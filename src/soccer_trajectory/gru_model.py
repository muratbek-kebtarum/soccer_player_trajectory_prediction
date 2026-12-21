"""Single-player GRU with a joint Gaussian forecast at each future frame."""

import torch
from torch import nn
from torch.nn import functional as F

from .gru_data import FUTURE
from .skillcorner import FRAMES_PER_SECOND


class PlayerGRU(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.encoder = nn.GRU(4, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden_size, FUTURE * 5))

    def forward(self, history):
        velocity = history.diff(dim=1) * FRAMES_PER_SECOND
        velocity = torch.cat((velocity[:, :1], velocity), dim=1)
        features = torch.cat((history, velocity), dim=-1)
        _, state = self.encoder(features)
        raw = self.head(state[-1]).unflatten(-1, (FUTURE, 5))
        mean = raw[..., :2]
        # Three entries of the lower Cholesky factor of the covariance.
        scale_x = F.softplus(raw[..., 2]) + 0.01
        coupling = raw[..., 3]
        scale_y = F.softplus(raw[..., 4]) + 0.01
        return mean, (scale_x, coupling, scale_y)


def squared_mahalanobis(target, mean, scale):
    scale_x, coupling, scale_y = scale
    error = target - mean
    z_x = error[..., 0] / scale_x
    z_y = (error[..., 1] - coupling * z_x) / scale_y
    return z_x.square() + z_y.square()


def gaussian_loss(target, mean, scale):
    scale_x, _, scale_y = scale
    return (
        0.5 * squared_mahalanobis(target, mean, scale)
        + scale_x.log() + scale_y.log()
    ).mean()
