"""A small program covering the operator families of the three release workloads."""

from __future__ import annotations

import torch
from torch import nn

from m2m.workload import Program


class TinyMix(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, channels, 3, padding="valid"), nn.BatchNorm2d(channels),
                                  nn.ReLU(), nn.MaxPool2d(2))
        self.block = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.head = nn.Linear(channels, 4)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.stem(image)
        x = x + torch.relu(self.block(x))
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        attended = nn.functional.scaled_dot_product_attention(self.q(tokens), self.k(tokens), self.v(tokens))
        return self.head(nn.functional.silu(attended).mean(1))


def _image(params: dict, seed: int) -> tuple[torch.Tensor]:
    size = int(params["image_size"])
    return (torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(seed)),)


def build(params: dict, *, seed: int) -> list[Program]:
    torch.manual_seed(seed)
    model = TinyMix(int(params["channels"])).eval()
    return [Program("forward", model, _image(params, seed + 1),
                    calibration=lambda: (_image(params, seed + 2 + i) for i in range(4)))]
