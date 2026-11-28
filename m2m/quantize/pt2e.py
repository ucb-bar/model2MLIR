"""Recipe-driven static int8 quantization of contractions with TorchAO PT2E.

PT2E observes tensor edges of an exported graph, folds inference BatchNorm into Conv,
and freezes weights as int8 tensors. The quantizer below annotates ``aten.conv2d`` and
``aten.linear``, whose weight output channels are axis 0, with the recipe's activation
and weight specs. With the ``activation_contraction`` family it also spells fused
attention as matmuls and annotates every matmul between two run-time activations with
the activation spec on both operands. Every other operation stays in float, and each
contraction result stays f32: the next contraction quantizes its own input edge.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from m2m.quantize.padding import normalize_conv2d_padding
from m2m.quantize.recipe import Recipe, RecipeError, bias_onto_accumulator_grid, quantization_spec, spell_attention


def _as_input_tuple(sample: Any) -> tuple[Any, ...]:
    if isinstance(sample, tuple):
        return sample
    if isinstance(sample, list):
        return tuple(sample)
    return (sample,)


def _owner_fqn(node: Any) -> str:
    """Deepest ``nn.Module`` path that produced ``node`` (empty for the root)."""
    stack = node.meta.get("nn_module_stack") or {}
    paths = [str(v[0]) for v in stack.values() if isinstance(v, (tuple, list)) and v and v[0]]
    return max(paths, key=lambda p: p.count("."), default="")


def drop_unused_graph_state(graph_module: Any) -> int:
    """Remove parameters/buffers no live ``get_attr`` reads.

    PT2E's frozen-weight conversion adds an int8 ``_frozen_param*`` but leaves the original
    fp32 parameter registered; a later export would lift both. Only state absent from the
    live graph is removed, so execution is unchanged.
    """
    live = {str(node.target) for node in graph_module.graph.nodes if node.op == "get_attr"}
    removed = 0
    for kind, named in (("_parameters", graph_module.named_parameters),
                        ("_buffers", graph_module.named_buffers)):
        for qualified_name in [name for name, _ in named(recurse=True)]:
            if qualified_name in live:
                continue
            parent = graph_module
            *owners, leaf = qualified_name.split(".")
            for part in owners:
                parent = getattr(parent, part)
            registry = getattr(parent, kind)
            if leaf in registry:
                del registry[leaf]
                removed += 1
    return removed


def _quantizer(recipe: Recipe) -> Any:
    from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, Quantizer

    activation = quantization_spec(recipe.activation, is_weight=False, eps=recipe.observer_epsilon)
    weight = quantization_spec(recipe.weight, is_weight=True, eps=recipe.observer_epsilon)
    contractions = {torch.ops.aten.conv2d.default, torch.ops.aten.linear.default}
    products = ({torch.ops.aten.matmul.default, torch.ops.aten.bmm.default}
                if "activation_contraction" in recipe.families else set())

    class RecipeQuantizer(Quantizer):
        def __init__(self) -> None:
            super().__init__()
            self.annotated: dict[str, int] = {}
            self.excluded: list[str] = []

        def annotate(self, graph_module: Any) -> Any:
            for node in graph_module.graph.nodes:
                if node.op != "call_function" or len(node.args) < 2:
                    continue
                if node.target not in contractions | products:
                    continue
                lhs, rhs = node.args[:2]
                if node.target in products:
                    # activation x activation only: a stored operand is a weight contraction
                    if any(getattr(x, "op", None) == "get_attr" for x in (lhs, rhs)):
                        continue
                fqn = _owner_fqn(node)
                if not recipe.selects(fqn):
                    self.excluded.append(fqn or node.name)
                    continue
                node.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map={lhs: activation, rhs: activation if node.target in products else weight},
                    _annotated=True)
                kind = str(node.target).split(".")[-2]
                self.annotated[kind] = self.annotated.get(kind, 0) + 1
            return graph_module

        def validate(self, graph_module: Any) -> None:
            del graph_module  # a program without selected contractions stays in float

    return RecipeQuantizer()


def quantize(model: torch.nn.Module, example_inputs: tuple[Any, ...], recipe: Recipe, *,
             calibration: Iterable[Any] | None = None) -> tuple[Any, dict[str, Any]]:
    """Calibrate and freeze ``model`` per ``recipe``; return the converted graph and stats.

    ``calibration`` yields input samples; when absent the example inputs are the only
    sample. At most ``recipe.calibration_samples`` samples are observed.
    """
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    model.eval()
    exported = torch.export.export(model, tuple(example_inputs)).module()
    padding = normalize_conv2d_padding(exported)
    attention = spell_attention(exported) if "activation_contraction" in recipe.families else []
    quantizer = _quantizer(recipe)
    prepared = prepare_pt2e(exported, quantizer)

    samples = (tuple(example_inputs),) if calibration is None else calibration
    observed = 0
    with torch.no_grad():
        for sample in samples:
            if observed >= recipe.calibration_samples:
                break
            prepared(*_as_input_tuple(sample))
            observed += 1
    if observed == 0:
        raise RecipeError("calibration observed no samples")

    converted = convert_pt2e(prepared, use_reference_representation=False, fold_quantize=True)
    bias = bias_onto_accumulator_grid(converted) if recipe.bias == "accumulator_grid" else None
    pruned = drop_unused_graph_state(converted)
    from torchao.quantization.pt2e import allow_exported_model_train_eval

    allow_exported_model_train_eval(converted)
    stats = {
        "annotated": dict(sorted(quantizer.annotated.items())),
        "excluded": sorted(set(quantizer.excluded)),
        "calibration_samples": observed,
        "conv2d_padding_normalizations": len(padding),
        "attention_spelled": sum(row["status"] == "spelled" for row in attention),
        "attention_kept_fused": [row for row in attention if row["status"] == "kept"],
        "pruned_state_tensors": pruned,
        "bias_grid": bias,
    }
    return converted, stats


__all__ = ["drop_unused_graph_state", "quantize"]
