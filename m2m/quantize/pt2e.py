# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
#
# Derived from Merlin (https://github.com/ucb-bar/merlin, branch mlsys27/full-model-optimization,
# commit e7df771e8d21a51d4a21a6eeaa50c1baa17a0006), src/merlin/targetgen/_recipe_quantizer.py
# (build_quantizer, apply_recipe, _has_floating_recipe_work).
# Modified: the static PT2E path only, without receipts, provenance, GPTQ, cross-layer
# equalization, bias correction, shared-grid sums, static planes or recipe extensions.
"""Quantize a PyTorch program as a ``quant_recipe`` describes, with TorchAO PT2E.

The program is exported; fused attention is spelled as matmuls when the recipe quantizes
activation contractions; those are rewritten into static per-head integer products
(:mod:`m2m.quantize.attention`); every other placed operation of a listed family is
annotated (contractions against stored weights through the recipe's epilogue when it has
one, closed operand sums and window means on the activation grid); PT2E calibrates on the
program's calibration samples and converts; the epilogue rewrite restates each annotated
contraction as the output path computes it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from m2m.quantize.rounding import refine
from m2m.quantize.recipe import (ACTIVATION_CONTRACTION, CONTRACTION, OPERAND_SUM, WINDOW_MEAN, Recipe,
                                 RecipeError, RepeatedObservationSkip, bias_onto_accumulator_grid,
                                 quantization_spec, recipe_operators, spell_attention)


def _as_input_tuple(sample: Any) -> tuple[Any, ...]:
    return tuple(sample) if isinstance(sample, (tuple, list)) else (sample,)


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


def _has_floating_recipe_work(exported: Any, recipe: Recipe) -> bool:
    """Whether an integral-input graph still computes a floating operation the recipe covers."""
    operators = recipe_operators()
    targets = {op for family in recipe.families for op in operators.get(family, ())}
    return any(node.op == "call_function" and node.target in targets
               and isinstance(value := node.meta.get("val"), torch.Tensor) and value.is_floating_point()
               for node in exported.graph.nodes)


def _batch_norm_consumers(graph):
    """Collect live convolution-to-normalization edges before PT2E folds weights."""
    aten = torch.ops.aten
    norms = {aten.batch_norm.default, aten._native_batch_norm_legit_no_training.default}
    convolution_packets = {aten.conv1d, aten.conv2d, aten.conv3d, aten.convolution}
    for node in graph.nodes:
        if node.op == "call_function" and node.target in norms and node.users:
            producer = node.args[0]
            if (isinstance(producer, torch.fx.Node)
                    and getattr(producer.target, "overloadpacket", None) in convolution_packets):
                yield producer, node


def build_quantizer(recipe: Recipe, layers: Mapping[str, tuple[str, str | None]]) -> Any:
    """The PT2E quantizer the recipe describes, limited to placed and admitted operations.

    ATen operator names alone cannot license quantization: a module the target does not
    absorb may call ``aten.linear`` internally. Export's ``nn_module_stack`` names the owning
    module; a leaf operation takes its module's placement, arithmetic owned by a container
    the placement of its own family.
    """
    from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, Quantizer

    from m2m.quantize import attention
    from m2m.quantize.epilogue import Epilogue
    from m2m.quantize.interlayer import Interlayer
    from m2m.quantize.placement import DEVICE, admits, decide

    body = recipe.body
    activation_spec, weight_spec = body["activation"], body["weight"]
    eps = recipe.observer_epsilon
    operators = recipe_operators()
    listed = recipe.families
    targets = set(operators[CONTRACTION])
    pairs = set(operators[ACTIVATION_CONTRACTION]) if ACTIVATION_CONTRACTION in listed else set()
    sums = set(operators[OPERAND_SUM]) if OPERAND_SUM in listed else set()
    means = set(operators[WINDOW_MEAN]) if WINDOW_MEAN in listed else set()
    dynamic = dict(body.get("dynamic") or {})
    dynamic_families = set(dynamic.get("families") or ())
    admission = body.get("software_admission")
    aten = torch.ops.aten
    #: What a value may pass through on its way to a reader without ceasing to be the same integers.
    transparent = {aten.relu.default, aten.relu_.default, aten.flatten.using_ints, aten.view.default,
                   aten.reshape.default, aten._unsafe_view.default, aten.contiguous.default, aten.dropout.default}
    #: Shape-only views keep a stored parameter's identity; any other producer makes a run-time value.
    weight_views = {aten.t.default, aten.transpose.int, aten.permute.default, aten.view.default,
                    aten.reshape.default, aten._unsafe_view.default, aten.contiguous.default}

    def owner(node: Any) -> str | None:
        stack = node.meta.get("nn_module_stack")
        if not isinstance(stack, Mapping) or not stack:
            return None
        paths = [entry[0] for entry in stack.values() if isinstance(entry, (tuple, list)) and entry]
        return str(paths[-1]) if paths else None

    def factors(node: Any) -> tuple[Any, ...]:
        """The operands of a contraction that are multiplied."""
        return node.args[1:3] if node.target == aten.addmm.default else node.args[:2]

    def admitted(node: Any, family: str) -> bool:
        operand = next(iter(factors(node)), None)
        value = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
        observed = {"operand_dtype": activation_spec["dtype"], "accum_dtype": body["accumulator_dtype"],
                    "rank": len(value.shape) if isinstance(value, torch.Tensor) else None,
                    "layout": "row_major_contiguous" if isinstance(value, torch.Tensor) and value.is_contiguous()
                    else None,
                    "scale_granularity": activation_spec["granularity"]}
        return admits(admission, family, observed)

    def stored_floating_weight(value: Any) -> bool:
        if not isinstance(value, torch.fx.Node):
            return False
        if value.op == "get_attr":
            tensor = value.meta.get("val")
            return isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
        return bool(value.op == "call_function" and value.target in weight_views and value.args
                    and stored_floating_weight(value.args[0]))

    def runtime_pair(node: Any) -> bool:
        """Both operands are run-time floating tensors (rank >= 2), neither a stored parameter."""
        operands = node.args[:2]
        if len(operands) < 2 or not all(isinstance(a, torch.fx.Node) for a in operands):
            return False
        if any(stored_floating_weight(a) for a in operands):
            return False
        values = [a.meta.get("val") for a in operands]
        return all(isinstance(v, torch.Tensor) and v.is_floating_point() and v.dim() >= 2 for v in values)

    def eligible(node: Any, family: str) -> bool:
        # An activation contraction is a contraction to the admission screen.
        if not admitted(node, CONTRACTION if family == ACTIVATION_CONTRACTION else family):
            return False
        if family == ACTIVATION_CONTRACTION and int(node.args[0].meta["val"].shape[-1]) <= attention.MIN_REDUCTION:
            return False
        if family == CONTRACTION:
            operands = factors(node)
            if len(operands) < 2 or not stored_floating_weight(operands[1]):
                return False
            value = operands[0].meta.get("val") if isinstance(operands[0], torch.fx.Node) else None
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                return False
        path = owner(node)
        if path is None:
            return False
        if path:
            if path in layers:
                placement, layer_family = layers[path]
                return placement == DEVICE and layer_family == family
            # Only a container (a module with planned leaves below it) owns functional arithmetic.
            if not any(fqn.startswith(path + ".") for fqn in layers):
                return False
        shape = None
        if family == CONTRACTION:
            kernel = factors(node)[1]
            while kernel.op == "call_function":
                kernel = kernel.args[0]
            value = kernel.meta.get("val")
            shape = list(value.shape) if value is not None and hasattr(value, "shape") else None
        return decide(body, {"fqn": "<root>", "kind": "functional", "family": family, "weight_shape": shape})[0] \
            == DEVICE

    def family_of(node: Any) -> str | None:
        if node.target in pairs and runtime_pair(node):
            return ACTIVATION_CONTRACTION
        if node.target in targets:
            return CONTRACTION
        if node.target in sums:
            return OPERAND_SUM
        if node.target in means:
            return WINDOW_MEAN
        return None

    def closable(nodes: Any) -> set[Any]:
        """Sums and means whose every reader is a quantized contraction or another such candidate.

        A sum on the integer grid pays its accuracy cost only when its result is requantized; one
        read by a normalization, or returned, stays a float add. A reader may itself be a
        candidate, so this is a fixpoint.
        """
        candidates = set()
        for node in nodes:
            if node.target in sums and eligible(node, OPERAND_SUM):
                if len([a for a in node.args[:2] if isinstance(a, torch.fx.Node) and a.op != "get_attr"]) == 2:
                    candidates.add(node)
            elif node.target in means and eligible(node, WINDOW_MEAN) and node.args \
                    and isinstance(node.args[0], torch.fx.Node):
                candidates.add(node)

        def readers(node: Any) -> list[Any]:
            found, pending = [], list(node.users)
            while pending:
                user = pending.pop()
                if user.op == "call_function" and user.target in transparent:
                    pending.extend(user.users)
                else:
                    found.append(user)
            return found

        while True:
            dropped = {node for node in candidates
                       if not (seen := readers(node)) or any(
                           (r.target not in targets or not eligible(r, CONTRACTION)) and r not in candidates
                           for r in seen)}
            if not dropped:
                return candidates
            candidates -= dropped

    def quantized_reader(reader: Any, source: Any) -> bool:
        """Whether ``reader`` quantizes ``source`` on the activation grid at its input."""
        family = family_of(reader) if reader.op == "call_function" else None
        if family == CONTRACTION and factors(reader) and factors(reader)[0] is source:
            return eligible(reader, family)
        return family == ACTIVATION_CONTRACTION and family not in dynamic_families and source in reader.args[:2]

    class RecipeQuantizer(Quantizer):
        def __init__(self) -> None:
            super().__init__()
            self.activation = quantization_spec(activation_spec, is_weight=False, eps=eps)
            self.weight = quantization_spec(weight_spec, is_weight=True, eps=eps)
            self.interlayer = Interlayer(self.activation, eps, body["interlayer"]["rectified_zero"]) \
                if body.get("interlayer") else None
            self.epilogue = Epilogue(body["epilogue"], activation_spec=self.activation, interlayer=self.interlayer) \
                if body.get("epilogue") else None
            self.annotated = {CONTRACTION: 0, OPERAND_SUM: 0, WINDOW_MEAN: 0}
            self.refused_by_placement = 0
            self.left_in_float = 0
            self.sites: list[dict[str, Any]] = []

        def rewrite_static_heads(self, graph_module: Any, samples: list) -> list[dict[str, Any]]:
            """Rewrite every placed activation contraction into its static per-head integer form."""
            if not dynamic_families:
                return []
            sites = [n for n in graph_module.graph.nodes if n.op == "call_function"
                     and family_of(n) == ACTIVATION_CONTRACTION and eligible(n, ACTIVATION_CONTRACTION)]
            try:
                self.sites = attention.rewrite_sites(graph_module, sites, dynamic, samples,
                                                     low=activation_spec["quant_min"],
                                                     high=activation_spec["quant_max"], eps=eps, owner=owner)
            except ValueError as error:
                raise RecipeError(f"static per-head scales: {error}") from error
            return self.sites

        def annotate(self, graph_module: Any) -> Any:
            nodes = list(graph_module.graph.nodes)
            kept = closable(nodes)
            self.left_in_float = sum(1 for n in nodes if (n.target in sums or n.target in means) and n not in kept)
            inter = self.interlayer
            if inter is not None:
                inter.select([n for n in nodes if n in kept and n.target in sums], self.epilogue.contractions,
                             quantized_reader)
                inter.annotate()
            for node in nodes:
                family = family_of(node)
                if family in dynamic_families:
                    continue  # rewritten by rewrite_static_heads, or kept there in floating point
                if family is not None and not eligible(node, family):
                    self.refused_by_placement += 1
                    continue
                if (node.target in sums or node.target in means) and node not in kept:
                    continue
                if inter is not None and node in inter.last:
                    self.annotated[OPERAND_SUM] += 1
                    continue
                if node.target in sums:
                    operands = [a for a in node.args[:2] if isinstance(a, torch.fx.Node) and a.op != "get_attr"]
                    node.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map={operand: self.activation for operand in operands}, _annotated=True)
                    self.annotated[OPERAND_SUM] += 1
                    continue
                if node.target in means:
                    node.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map={node.args[0]: inter and inter.reads(node.args[0]) or self.activation},
                        _annotated=True)
                    self.annotated[WINDOW_MEAN] += 1
                    continue
                if node.target not in targets or len(node.args) < 2:
                    continue
                operand, kernel = factors(node)
                stored = self.weight
                if weight_spec["granularity"] == "channel" and node.target in (
                        *operators[ACTIVATION_CONTRACTION], aten.addmm.default):
                    # A matmul's stored [..., K, N] operand has its output channels on the LAST axis.
                    stored = quantization_spec(weight_spec, is_weight=True, eps=eps,
                                               channel_axis=kernel.meta["val"].dim() - 1)
                if self.epilogue is not None and node.target in self.epilogue.contractions:
                    self.epilogue.annotate(node, stored, quantized_reader, owner(node))
                else:
                    node.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map={operand: self.activation, kernel: stored}, _annotated=True)
                self.annotated[CONTRACTION] += 1
            return graph_module

        def validate(self, graph_module: Any) -> None:
            del graph_module  # a program without selected operations stays in float

    return RecipeQuantizer()


def quantize(model: torch.nn.Module, example_inputs: tuple[Any, ...], recipe: Recipe, *,
             calibration: Iterable[Any] | None = None, source: Any = None,
             record_pt2e: Callable[[str], None] | None = None) -> tuple[Any | None, dict[str, Any]]:
    """Calibrate and convert ``model`` per ``recipe``; return the converted graph and stats.

    ``calibration`` is the program's calibration corpus; without one the example inputs are
    the only sample. At most ``recipe.calibration_count`` samples are observed. Returns
    ``(None, stats)`` when the recipe covers no floating operation of the program.
    ``record_pt2e`` receives the converted FX text before recipe-specific rewrites.
    """
    from torchao.quantization.pt2e import allow_exported_model_train_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from m2m.coverage import carry_lineage
    from m2m.quantize import attention
    from m2m.quantize.padding import normalize_conv2d_padding
    from m2m.quantize.placement import plan_layers

    model.eval()
    exported = source.module() if source is not None else torch.export.export(model, tuple(example_inputs)).module()
    if (recipe.body.get("dynamic") and any(
        str(node.target) == "m2m_math.ordered_matmul.default" for node in exported.graph.nodes
    )):
        raise RecipeError("dynamic activation contractions cannot replace explicit ordered_matmul arithmetic")
    padding = normalize_conv2d_padding(exported)
    spelled = spell_attention(exported) if ACTIVATION_CONTRACTION in recipe.families else []
    tensors = [t for t in example_inputs if isinstance(t, torch.Tensor)]
    if tensors and not any(torch.is_floating_point(t) for t in tensors) and not _has_floating_recipe_work(exported,
                                                                                                          recipe):
        return None, {"applied": False}
    quantizer = build_quantizer(recipe, plan_layers(recipe.body, model))
    limit = recipe.calibration_count
    samples = list(calibration)[:limit] if calibration is not None else [tuple(example_inputs)]
    if not samples:
        raise RecipeError("calibration observed no samples")
    sites = quantizer.rewrite_static_heads(exported, samples)
    if any(site["status"] == "rewritten" for site in sites):
        attention.verify_sites(exported, sites, [tuple(example_inputs), *samples][:attention.AGREEMENT_SAMPLE_LIMIT])
        if failing := attention.below_bar(sites, recipe.site_agreement):
            raise RecipeError(f"{len(failing)} activation contraction(s) miss the recipe's site agreement bar, "
                              f"first {failing[0]['node']}: {failing[0]['verification']}")
    normalization_edges = list(_batch_norm_consumers(exported.graph)) if source is not None else []
    prepared = prepare_pt2e(exported, quantizer)
    live = set(prepared.graph.nodes)
    for conv, norm in normalization_edges:
        if conv in live and norm not in live:
            carry_lineage(conv, norm)
    with torch.no_grad(), RepeatedObservationSkip(prepared), attention.exact_integer_mm():
        for sample in samples:
            prepared(*_as_input_tuple(sample))
    policy, weight = recipe.body.get("framework_capture_policy") or {}, recipe.body["weight"]
    gptq = weight.get("rounding") == "gptq"
    correct = bool((recipe.body.get("recovery") or {}).get("bias_correction"))
    refined = steps = None
    revisited = [_as_input_tuple(s) for s in samples[:policy.get("rounding_samples", len(samples))]]
    if quantizer.interlayer is not None and quantizer.interlayer.sums:
        steps = quantizer.interlayer.settle(prepared, revisited)
    if gptq or correct:
        refined = refine(prepared, revisited, gptq=gptq, correct_bias=correct,
                         low=weight["quant_min"], high=weight["quant_max"])
    converted = convert_pt2e(prepared, use_reference_representation=False, fold_quantize=True)
    if record_pt2e is not None:
        record_pt2e(converted.code)
    epilogue, inter = quantizer.epilogue, quantizer.interlayer
    interlayer = None
    if inter is not None and inter.sums:
        interlayer = {"shared_steps": steps, "narrowed_branches": inter.narrow_branches(converted, epilogue.sites)}
    island = epilogue.finish(converted, recipe.body.get("float_island")) if epilogue is not None else None
    if inter is not None:
        interlayer = {**(interlayer or {}), **inter.restate_sums(converted)}
    bias = bias_onto_accumulator_grid(converted) \
        if recipe.body["bias_domain"] == "accumulator" and epilogue is None else None
    pruned = drop_unused_graph_state(converted)
    allow_exported_model_train_eval(converted)
    rewritten = [s for s in sites if s["status"] == "rewritten"]
    stats = {
        "applied": True,
        "annotated": quantizer.annotated,
        "refused_by_placement": quantizer.refused_by_placement,
        "sums_and_means_left_in_float": quantizer.left_in_float,
        "calibration_samples": len(samples),
        "conv2d_padding_normalizations": len(padding),
        "attention_spelled": sum(row["status"] == "spelled" for row in spelled),
        "attention_kept_fused": [row for row in spelled if row["status"] == "kept"],
        "static_heads": {"rewritten": len(rewritten),
                         "integer_contractions": sum(s["integer_contractions"] for s in rewritten),
                         "kept": [s for s in sites if s["status"] != "rewritten"],
                         "sites": [{k: s[k] for k in ("node", "owner", "shapes", "planes", "verification")}
                                   for s in rewritten]},
        "epilogue": epilogue.census() if epilogue is not None else None,
        "interlayer": interlayer,
        "weight_refinement": refined,
        "float_island": island,
        "bias_grid": bias,
        "pruned_state_tensors": pruned,
    }
    return converted, stats


__all__ = ["build_quantizer", "drop_unused_graph_state", "quantize"]
