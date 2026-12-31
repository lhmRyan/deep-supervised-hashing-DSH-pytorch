import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatialLRN(nn.Module):
    def forward(self, x):
        energy = F.avg_pool2d(x.square(), 3, stride=1, padding=1)
        return x * (1 + 5e-5 * energy).pow(-0.75)


class DSH(nn.Module):
    """Caffe DSH architecture, with unbounded outputs from ip1."""

    def __init__(self, bits=12, image_size=32):
        super().__init__()
        if bits < 1 or image_size not in (32, 64):
            raise ValueError("bits must be positive and image_size must be 32 or 64")
        self.bits = bits
        self.image_size = image_size
        self.conv1 = nn.Conv2d(3, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 32, 5, padding=2)
        self.conv3 = nn.Conv2d(32, 64, 5, padding=2)
        self.norm1 = SpatialLRN()
        self.norm2 = SpatialLRN()
        self.ip2 = nn.Linear(64 * (image_size // 8) ** 2, 500)
        self.ip1 = nn.Linear(500, bits)
        for layer in (self.conv1, self.conv2, self.conv3, self.ip2, self.ip1):
            bound = math.sqrt(3 / layer.weight[0].numel())
            nn.init.uniform_(layer.weight, -bound, bound)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.norm1(F.max_pool2d(self.conv1(x), 3, 2, ceil_mode=True).relu())
        x = self.norm2(F.avg_pool2d(self.conv2(x), 3, 2, ceil_mode=True).relu())
        x = F.avg_pool2d(self.conv3(x).relu(), 3, 2, ceil_mode=True)
        return self.ip1(self.ip2(x.flatten(1)).relu())


def hashing_loss(codes, labels, margin=None, tradeoff=0.01, *, caffe_gradient=True):
    """All unordered pairs in a batch, plus per-image quantization penalty."""
    if codes.ndim != 2 or len(codes) < 2:
        raise ValueError("codes must have shape [batch >= 2, bits]")
    if labels.ndim not in (1, 2) or len(labels) != len(codes):
        raise ValueError("labels must have shape [batch] or [batch, classes]")
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels.flatten()
    n, bits = codes.shape
    margin = 2 * bits if margin is None else margin
    i, j = torch.triu_indices(n, n, offset=1, device=codes.device)
    distance = (codes[i] - codes[j]).square().sum(dim=1)
    similar = (
        labels[i] == labels[j]
        if labels.ndim == 1
        else ((labels[i] > 0) & (labels[j] > 0)).any(dim=1)
    )
    pair = torch.where(similar, distance, (margin - distance).relu()).sum() / (n * (n - 1))
    if caffe_gradient:
        # Caffe's forward reports the full value, while backward halves its pair gradient.
        pair = (pair + pair.detach()) * 0.5
        # Match the Caffe subgradient at -1, 0 and +1 as well.
        quantization = torch.where(
            codes < -1, -codes - 1,
            torch.where(codes <= 0, codes + 1, torch.where(codes < 1, 1 - codes, codes - 1)),
        )
    else:
        quantization = (codes.abs() - 1).abs()
    return pair + tradeoff * quantization.sum() / n
