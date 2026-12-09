"""The ``prov.family`` vocabulary stays small, fixed and complete.

Downstream consumers match a bounded set of families rather than inspecting bespoke
``linalg.generic`` bodies, so every compute op must carry a family from the fixed set.
"""

from __future__ import annotations

from collections import Counter

import torch
import torch.nn as nn

import m2m
from m2m.ir.import_fx import _FAMILY_OF, _OP_TYPE_TAXONOMY

VOCABULARY = set(_FAMILY_OF.values()) | {family for _, family in _OP_TYPE_TAXONOMY.values()}


class _Net(nn.Module):
    """Contraction, normalization, elementwise, reduce and layout families in one block."""

    def __init__(self) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(32)
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.o = nn.Linear(32, 32)

    def forward(self, x):
        x = self.ln(x)
        q, k, v = self.q(x), self.k(x), self.v(x)
        attn = torch.softmax(q @ k.transpose(-1, -2) / 5.0, dim=-1)
        out = self.o(attn @ v)
        return torch.relu(out) + x.mean(-1, keepdim=True)


def _families() -> tuple[Counter, int]:
    module = m2m.convert(_Net().eval(), (torch.randn(2, 8, 32),)).module
    generics = [op for op in module.walk() if op.name == "linalg.generic"]
    untagged = sum("prov.family" not in op.attributes for op in generics)
    families = Counter(op.attributes["prov.family"].data for op in module.walk()
                       if "prov.family" in op.attributes)
    return families, untagged


def test_no_untagged_generics():
    _, untagged = _families()
    assert untagged == 0


def test_families_within_canonical_vocabulary():
    families, _ = _families()
    assert set(families) <= VOCABULARY, set(families) - VOCABULARY
    assert {"contraction", "normalization"} <= set(families)
