"""torchvision ResNet-50 v1.5 with seeded random weights."""

from __future__ import annotations

import torch
import torchvision

from m2m.workload import Program


def _images(params: dict, seed: int) -> tuple[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    size = int(params["image_size"])
    return (torch.randn(int(params["batch"]), 3, size, size, generator=generator),)


def build(params: dict, *, seed: int) -> list[Program]:
    torch.manual_seed(seed)
    model = torchvision.models.resnet50(weights=None).eval()
    return [Program("forward", model, _images(params, seed + 1),
                    calibration=lambda i: _images(params, seed + 2 + i))]
