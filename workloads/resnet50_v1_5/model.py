"""torchvision ResNet-50 v1.5: one ``forward`` program, image ``[1, 3, 224, 224]`` -> logits.

Weights are torchvision's ``IMAGENET1K_V2`` (``weights = "pretrained"``, read offline from
``TORCH_HOME``) or seeded random values (``"random"``). The input is a seeded synthetic
image (``image_seed``). Calibration reads ``calibration`` (an ``.npz`` of preprocessed
``images`` ``[N, 1, 3, 224, 224]``, observed in order), or ``calibration_samples`` seeded
random images.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
import torchvision

from m2m.workload import Program


def _calibration(params: dict, seed: int) -> Iterator[tuple[torch.Tensor]]:
    if params["calibration"]:
        with np.load(params["calibration"]) as data:
            images = np.ascontiguousarray(data["images"], dtype=np.float32)
        if images.ndim == 4:
            images = images[:, None]
        if images.ndim != 5 or list(images.shape[1:]) != [1, 3, 224, 224]:
            raise ValueError("calibration images must be [N, 1, 3, 224, 224]")
        for image in torch.from_numpy(images):
            yield (image,)
        return
    generator = torch.Generator().manual_seed(seed + 1)
    for _ in range(int(params["calibration_samples"])):
        yield (torch.randn(1, 3, 224, 224, generator=generator),)


def build(params: dict, *, seed: int) -> list[Program]:
    if params["weights"] == "pretrained":
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    elif params["weights"] == "random":
        torch.manual_seed(seed)
        model = torchvision.models.resnet50(weights=None)
    else:
        raise ValueError(f"weights must be 'pretrained' or 'random', got {params['weights']!r}")
    image = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(int(params["image_seed"])))
    return [Program("forward", model.eval(), (image,), calibration=lambda: _calibration(params, seed))]
