"""model2MLIR: PyTorch / TorchAO programs -> standard MLIR (linalg-on-tensors).

    import m2m
    result = m2m.convert(model, (example_input,))
    print(result.mlir_text)

Top-level names resolve lazily, so importing ``m2m`` or the torch-free
``m2m.ir.quant`` dialect does not import torch.
"""

from __future__ import annotations

import importlib

__version__ = "0.1.0"

_LAZY: dict[str, str] = {
    "ConversionError": "m2m.api",
    "ConversionResult": "m2m.api",
    "convert": "m2m.api",
    "ordered_matmul": "m2m.ordered_math",
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name: str):  # PEP 562
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'm2m' has no attribute {name!r}")
    obj = getattr(importlib.import_module(target), name)
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
