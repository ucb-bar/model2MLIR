"""torchvision ResNet-18: one ``forward`` program, image ``[1, 3, image_size, image_size]`` -> logits.

A block is two padded 3x3 convolutions, so the first one reads the sum that the block before it stored
through its border: an int8 recipe that keeps sums in int8 needs ``rectified_zero: 0``. Weights are
torchvision's ``IMAGENET1K_V1`` (``weights = "pretrained"``, read offline from ``TORCH_HOME``) or seeded
random values (``"random"``). Input and calibration are those of ``resnet50_v1_5``, at ``image_size``: a smaller
image gives every layer another shape, and calibration then reads the centre of each stored image.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
import torchvision

from m2m.workload import Program


def _calibration(params: dict, seed: int) -> Iterator[tuple[torch.Tensor]]:
    size = int(params["image_size"])
    if params["calibration"]:
        with np.load(params["calibration"]) as data:
            images = np.ascontiguousarray(data["images"], dtype=np.float32)
        if images.ndim == 4:
            images = images[:, None]
        if images.ndim != 5 or list(images.shape[1:]) != [1, 3, 224, 224]:
            raise ValueError("calibration images must be [N, 1, 3, 224, 224]")
        edge = (224 - size) // 2
        for image in torch.from_numpy(np.ascontiguousarray(images[..., edge:edge + size, edge:edge + size])):
            yield (image,)
        return
    generator = torch.Generator().manual_seed(seed + 1)
    for _ in range(int(params["calibration_samples"])):
        yield (torch.randn(1, 3, size, size, generator=generator),)


def build(params: dict, *, seed: int) -> list[Program]:
    if params["weights"] == "pretrained":
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    elif params["weights"] == "random":
        torch.manual_seed(seed)
        model = torchvision.models.resnet18(weights=None)
    else:
        raise ValueError(f"weights must be 'pretrained' or 'random', got {params['weights']!r}")
    size = int(params["image_size"])
    if not 32 <= size <= 224:
        raise ValueError(f"image_size must be 32 to 224, got {size}")
    image = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(int(params["image_seed"])))
    return [Program("forward", model.eval(), (image,), calibration=lambda: _calibration(params, seed))]
