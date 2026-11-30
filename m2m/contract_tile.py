"""Export an explicitly selected numerical implementation across the FX/MLIR boundary.

The backend registers both its executable reference and its abstract shape/dtype
function for a particular design and contract digest before export or execution.
"""
import torch

_implementations = {}


def register_implementation(unit, mapping, design_sha256, contract_sha256, implementation, *, fake):
    key = (unit, mapping, design_sha256, contract_sha256)
    if key in _implementations and _implementations[key] != (implementation, fake):
        raise ValueError(f"a different implementation is already registered for {key}")
    _implementations[key] = implementation, fake


@torch.library.custom_op("merlin_contract::tile", mutates_args=())
def tile(lhs: torch.Tensor, rhs: torch.Tensor, unit: str, mapping: str, design_sha256: str,
         contract_sha256: str, seed: torch.Tensor | None = None) -> torch.Tensor:
    implementation, _ = _implementations[unit, mapping, design_sha256, contract_sha256]
    return implementation(lhs, rhs, seed)


@tile.register_fake
def _fake(lhs, rhs, unit, mapping, design_sha256, contract_sha256, seed=None):
    _, abstract = _implementations[unit, mapping, design_sha256, contract_sha256]
    return abstract(lhs, rhs, seed)
