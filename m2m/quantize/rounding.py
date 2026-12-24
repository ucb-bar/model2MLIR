# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
#
# Derived from Merlin (https://github.com/ucb-bar/merlin, branch mlsys27/full-model-optimization,
# commit e7df771e8d21a51d4a21a6eeaa50c1baa17a0006), src/merlin/targetgen/_gptq.py.
# Modified: static conv2d and linear weights on the observer's own scales, without receipts.
"""Choose stored weight codes and biases from calibration inputs, on the recipe's own scales.

Rounding each weight to the nearest code lets the errors of correlated inputs add up. GPTQ
(https://arxiv.org/abs/2210.17323) rounds one input column at a time and moves its error onto the
columns not yet rounded, weighted by the second moment of the calibration inputs. Bias correction
then removes the mean output error the rounding leaves in each channel.

Both run between calibration and conversion and change only the stored floating weight and bias, so
the scales, the integer types and the program's operations stay what the recipe states.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

#: Fraction of the mean input energy added to the diagonal before the inverse.
DAMPING = 0.01
BLOCK = 128


def _attribute(module: Any, target: str) -> Any:
    for part in str(target).split("."):
        module = getattr(module, part)
    return module


def _rows(x: Any, node: Any) -> Any:
    """The contraction's input vectors, one row per output position, in ``weight.flatten(1)`` order."""
    import torch

    if node.target != torch.ops.aten.conv2d.default:
        return x.reshape(-1, x.shape[-1])
    weight = node.args[1].meta["val"] if "val" in node.args[1].meta else node.args[1].args[0].meta["val"]
    stride, padding, dilation = (node.args[i] if len(node.args) > i else default
                                 for i, default in ((3, 1), (4, 0), (5, 1)))
    patches = torch.nn.functional.unfold(x, tuple(weight.shape[2:]), dilation=dilation, padding=padding, stride=stride)
    return patches.transpose(1, 2).reshape(-1, patches.shape[1])


def codes(weight: Any, scales: Any, moment: Any, low: int, high: int) -> Any:
    """GPTQ's integer codes for ``weight`` (``[outputs, inputs]``) on one fixed scale per output."""
    import torch

    w, h = weight.double().clone(), moment.double().clone()
    still = h.diagonal() <= 0  # an input calibration never moved gives no evidence: round it to nearest
    h[still, still] = 1.0
    order = torch.argsort(h.diagonal(), descending=True, stable=True)
    w, h = w[:, order], h[order][:, order]
    h.diagonal().add_(DAMPING * h.diagonal().mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    upper = torch.linalg.cholesky(inverse, upper=True)
    scale = scales.double().reshape(-1, 1)
    chosen = torch.zeros_like(w)
    for start in range(0, w.shape[1], BLOCK):
        stop = min(start + BLOCK, w.shape[1])
        errors = torch.zeros(w.shape[0], stop - start, dtype=torch.float64)
        for j in range(start, stop):
            column = w[:, j:j + 1]
            q = torch.clamp(torch.round(column / scale), low, high)
            chosen[:, j:j + 1] = q
            error = (column - q * scale) / upper[j, j]
            errors[:, j - start:j - start + 1] = error
            if j + 1 < stop:
                w[:, j + 1:stop] -= error @ upper[j:j + 1, j + 1:stop]
        if stop < w.shape[1]:
            w[:, stop:] -= errors @ upper[start:stop, stop:]
    return chosen[:, torch.argsort(order)]


def refine(prepared: Any, samples: Iterable[tuple[Any, ...]], *, gptq: bool, correct_bias: bool,
           low: int, high: int) -> dict[str, Any]:
    """Refine every observed stored weight of a calibrated PT2E graph in place."""
    import torch

    contractions = (torch.ops.aten.conv2d.default, torch.ops.aten.linear.default)
    sites = {}
    for node in prepared.graph.nodes:
        if node.op != "call_function" or node.target not in contractions or len(node.args) < 2:
            continue
        observed = node.args[1]
        if getattr(observed, "op", None) != "call_module" or observed.args[0].op != "get_attr":
            continue
        if node.target == contractions[0] and len(node.args) > 6 and node.args[6] != 1:
            continue
        sites[node] = observed
    moments, means = {}, {}

    class Watch(torch.fx.Interpreter):
        def run_node(self, node: Any) -> Any:
            if node in sites:
                rows = _rows(self.env[node.args[0]], node).float()
                previous, total, count = moments.get(node), *means.get(node, (0.0, 0))
                if gptq:
                    moments[node] = rows.T @ rows + (0 if previous is None else previous)
                means[node] = total + rows.double().sum(0), count + len(rows)
            return super().run_node(node)

    observed_samples = 0
    with torch.no_grad():
        for sample in samples:
            Watch(prepared, garbage_collect_values=True).run(*sample)
            observed_samples += 1
        for node, observer in sites.items():
            parameter = _attribute(prepared, observer.args[0].target)
            scales, zeros = _attribute(prepared, observer.target).calculate_qparams()
            if bool((zeros != 0).any()):
                raise ValueError(f"{node.name}: weight refinement needs symmetric scales")
            weight = parameter.detach().flatten(1).double()
            scale = scales.double().reshape(-1, 1).expand(weight.shape[0], 1)
            total, count = means[node]
            integer = (codes(weight, scale, moments.pop(node) / count, low, high) if gptq
                       else torch.clamp(torch.round(weight / scale), low, high))
            rounded = integer * scale
            if gptq:
                parameter.data.copy_(rounded.reshape(parameter.shape))
            bias = node.args[2] if len(node.args) > 2 else None
            while getattr(bias, "op", None) == "call_module":
                bias = bias.args[0]
            if correct_bias and getattr(bias, "op", None) == "get_attr":
                stored = _attribute(prepared, bias.target)
                stored.data.add_(((weight - rounded) @ (total / count)).to(stored.dtype))
    return {"sites": len(sites), "samples": observed_samples, "gptq": gptq, "bias_correction": correct_bias}


__all__ = ["codes", "refine"]
