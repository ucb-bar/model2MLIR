"""Quantize each matrix product to the data format a policy names, with TorchAO PT2E.

A ``format_policy`` is data derived on the compiler side, like a ``quant_recipe``: the data formats, which operand
formats each choice stands for, a default choice, and the layers that take another one. The quantizer annotates every
matrix product with the choice of its layer. TorchAO inserts one observer per operand. A calibrated integer format
uses TorchAO's own observers and quantize/dequantize operators. Every other format uses :class:`EncodeObserver`, whose
``convert`` step inserts the encode and decode operators of :mod:`m2m.ir.block_scaled`. Finally each product of decoded
operands becomes one ``m2m_float.matmul``, which the importer emits with the element types in its operand types.
"""

import json
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cached_property, partial
from pathlib import Path
from typing import Any

import torch
from torchao.quantization.pt2e import allow_exported_model_train_eval
from torchao.quantization.pt2e.constant_fold import constant_fold
from torchao.quantization.pt2e.observer import ObserverBase, PartialWrapper
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import (
    QuantizationAnnotation,
    QuantizationSpec,
    Quantizer,
    SharedQuantizationSpec,
)

from m2m.coverage import carry_lineage
from m2m.ir import block_scaled, float_storage
from m2m.quantize.integerize import integerize_pt2e
from m2m.quantize.pt2e import drop_unused_graph_state
from m2m.quantize.recipe import RecipeError, quantization_spec, spell_attention

aten = torch.ops.aten
# The operand indices of each product: A is [..., m, k]; B is [..., k, n], or [n, k] for a linear layer's weight.
PRODUCTS = {aten.linear.default: ("n", "k"), aten.matmul.default: ("k", "n"), aten.mm.default: ("k", "n"),
            aten.bmm.default: ("k", "n")}
# (exponent bits, mantissa bits, use of the special codes) of the encodings the importer has a type for.
ELEMENTS = {(2, 1, "finite"): "f4E2M1FN", (2, 3, "finite"): "f6E2M3FN", (3, 2, "finite"): "f6E3M2FN",
            (4, 3, "nan_only"): "f8E4M3FN", (5, 2, "ieee"): "f8E5M2"}
RESULTS = {(8, 7, "ieee"): torch.bfloat16, (5, 10, "ieee"): torch.float16, (8, 23, "ieee"): torch.float32}
_SCALE = (8, 0, "nan_only")
_FIELDS = {"schema", "formats", "choices", "default", "alternatives"}


class FormatError(RecipeError):
    """The policy asks for something this quantizer does not do, or that the program does not have."""


def _encoding(record):
    return tuple(record.get(key) for key in ("exponent_bits", "mantissa_bits", "specials"))


@dataclass(frozen=True)
class Encoding:
    """How one operand is stored: an element type, and one power-of-two scale per ``block`` elements along K."""
    element: str
    block: int | None = None
    scale: tuple[int, int] | None = None  # from block_scaled.scale_rule
    smallest_peak: float = 2.0**-126


@dataclass(frozen=True)
class Choice:
    """The operand formats behind one name of the policy. ``None`` leaves the product in floating point."""
    name: str
    a: Any = None
    b: Any = None
    result: torch.dtype | None = None


class Policy:
    """A validated ``format_policy``. Every field is used or refused by name."""

    def __init__(self, body: Mapping[str, Any] | str | Path):
        if not isinstance(body, Mapping):
            body = json.loads(Path(body).read_text())
        if body.get("schema") != "format_policy" or set(body) - _FIELDS:
            raise FormatError(f"expected a format_policy with {sorted(_FIELDS)}, got {sorted(body)}")
        self.body = body
        self.alternatives = {name: list(patterns) for name, patterns in body.get("alternatives", {}).items()}
        if missing := {body["default"], *self.alternatives} - set(body["choices"]):
            raise FormatError(f"no choice describes {sorted(missing)}")

    @cached_property
    def choices(self) -> dict[str, Choice]:
        return {name: self._choice(name, row) for name, row in self.body["choices"].items()}

    def _choice(self, name, row):
        if row is None:
            return Choice(name)
        if set(row) - {"a", "b", "c", "axes", "encode"}:
            raise FormatError(f"{name}: unknown fields {sorted(set(row) - {'a', 'b', 'c', 'axes', 'encode'})}")
        if set(row.get("encode", {})) - {"a", "b"}:
            raise FormatError(f"{name}: encode has the options of a and those of b")
        operands = [self._operand(row, role, indices) for role, indices in (("a", ("m", "k")), ("b", ("k", "n")))]
        integers = [isinstance(operand, dict) for operand in operands]
        result = self.body["formats"][row["c"]]
        if all(integers):
            if result["kind"] != "signed_integer" or result["bits"] != 32:
                raise FormatError(f"{name}: an integer product accumulates in int32")
            return Choice(name, *operands)
        if any(integers) or (operands[0].block, _encoding(result) in RESULTS) != (operands[1].block, True):
            raise FormatError(f"{name}: a product needs operands of one kind with one block size, and a float result")
        return Choice(name, *operands, RESULTS[_encoding(result)])

    def _operand(self, row, role, indices):
        """The recipe-style tensor spec of an integer operand, or the :class:`Encoding` of a floating one."""
        name = row[role]
        record = self.body["formats"][name]
        if record.get("codebook") or len(record.get("scales", ())) > 1:
            raise FormatError(f"{name}: codebooks and nested scales are not supported")
        bound, sizes, scale = row.get("axes", {}).get(role, {}), dict.fromkeys(indices, 1), None
        for scale in record.get("scales", ()):
            for axis, size in scale["block"]:
                sizes[indices[axis] if isinstance(axis, int) else bound.get(axis, axis)] = size
        if set(sizes) != set(indices):
            raise FormatError(f"{name}: its blocks run along {sorted(set(sizes) - set(indices))}, "
                              f"which is no index of {role}")
        encode = dict(row.get("encode", {}).get(role, {}))
        free, size = indices[role == "b"], sizes["k"]
        if record["kind"] == "signed_integer":
            if (record["bits"] != 8 or scale is None or _encoding(scale["type"]) != (8, 23, "ieee")
                    or scale.get("zero_point") or size is not None or (role == "a" and sizes[free] is not None)):
                raise FormatError(f"{name}: expected symmetric int8 with f32 scales, per tensor or per weight channel")
            low = encode.get("quant_min", -128 if role == "a" else -127)
            return {"granularity": "tensor" if sizes[free] is None else "channel", "quant_min": low, "quant_max": 127,
                    "observer": encode.get("observer", "histogram") if role == "a" else "minmax"}
        if record["kind"] != "floating" or _encoding(record) not in ELEMENTS:
            raise FormatError(f"{name}: no element type for {_encoding(record)}")
        if set(encode) - {"mode", "max_exp", "max_pos", "smallest_peak"} or (scale is None and encode):
            raise FormatError(f"{name}: unknown encoding options {sorted(encode)}")
        if scale is None:
            return Encoding(ELEMENTS[_encoding(record)])
        if _encoding(scale["type"]) != _SCALE or scale["type"]["signed"] or size is None or sizes[free] != 1:
            raise FormatError(f"{name}: expected one E8M0 scale per block along the contraction index")
        smallest, element = encode.pop("smallest_peak", 2.0**-126), ELEMENTS[_encoding(record)]
        try:
            return Encoding(element, size, block_scaled.scale_rule(element, **encode), smallest)
        except ValueError as error:
            raise FormatError(f"{name}: {error}") from None

    def choose(self, layer: str) -> str:
        """The choice for a layer, by its module path: the first alternative with a matching pattern, or the default."""
        return next((name for name, patterns in self.alternatives.items()
                     if any(fnmatchcase(layer, pattern) for pattern in patterns)), self.body["default"])


class EncodeObserver(ObserverBase):
    """Stands for one encoded operand. The scales are computed from the values themselves, so nothing is calibrated.

    ``convert_pt2e`` silently removes an observer that is not an ``ObserverBase``, so the base class matters.
    """

    def __init__(self, encoding: Encoding, axis: int, **_qspec):
        super().__init__(dtype=torch.int8)
        self.encoding, self.axis = encoding, axis

    def forward(self, value):
        return value

    def calculate_qparams(self):
        raise NotImplementedError("scales are computed when the operand is encoded")

    def convert(self, model: torch.fx.GraphModule, node: torch.fx.Node) -> None:
        """TorchAO's hook: replace the observer by an encode followed by a decode."""
        graph, source, how = model.graph, node.args[0], self.encoding
        with graph.inserting_before(node):
            finite = graph.call_function(aten.all.default, (graph.call_function(aten.isfinite.default, (source,)),))
            graph.call_function(aten._assert_async.msg, (finite, "floating encoding requires finite lanes"))
            if how.block is None:
                wide = graph.call_function(aten.to.dtype, (source, torch.float32))
                codes = graph.call_function(float_storage._encode._opoverload, (wide, how.element))
                value = graph.call_function(float_storage.decode._opoverload, (codes, how.element))
            else:
                pair = graph.call_function(block_scaled._block_encode._opoverload, (
                    source, how.element, self.axis, how.block, *how.scale, how.smallest_peak))
                codes, scales = (graph.call_function(operator.getitem, (pair, i)) for i in (0, 1))
                value = graph.call_function(block_scaled.block_decode._opoverload,
                                            (codes, scales, how.element, self.axis, how.block))
        node.replace_all_uses_with(value)
        graph.erase_node(node)


def _layer(node):
    """The path of the innermost module that owns a call."""
    stack = node.meta.get("nn_module_stack") or {}
    return str(list(stack.values())[-1][0]) if stack else ""


class FormatQuantizer(Quantizer):
    """Annotates every matrix product of floating operands with the formats of its layer."""

    def __init__(self, policy: Policy):
        super().__init__()
        self.policy, self.sites, self._edges = policy, [], {}

    def _spec(self, value, node, operand, axis, *, weight):
        """The spec of one operand. Products that encode a value the same way share one observer.

        TorchAO merges the observers of one value when their specs agree on dtype, range and scheme. Every encoding
        here is stored as int8, so two formats of one value would silently become one. The annotation turns that off
        and this method states the sharing.
        """
        edge = self._edges.setdefault((value, repr(operand), axis, weight), (value, node))
        if edge != (value, node):
            return SharedQuantizationSpec(edge)
        if isinstance(operand, dict):
            return quantization_spec(operand, is_weight=weight, eps=torch.finfo(torch.float32).eps, channel_axis=axis)
        return QuantizationSpec(torch.int8, PartialWrapper(partial(EncodeObserver, encoding=operand, axis=axis)))

    def annotate(self, model):
        for node in model.graph.nodes:
            if node.op != "call_function" or node.target not in PRODUCTS:
                continue
            a, b = node.args[:2]
            if not all(a.meta["val"].is_floating_point() and a.meta["val"].dim() >= 2 for a in (a, b)):
                continue
            layer = _layer(node)
            choice = self.policy.choices[self.policy.choose(layer)]
            formats = self.policy.body["choices"][choice.name]
            self.sites.append({"site": node.name, "layer": layer, "operator": str(node.target), "choice": choice.name,
                               "formats": None if formats is None else {key: formats[key] for key in "abc"}})
            if choice.a is None:
                continue
            if a is b:
                raise FormatError(f"{node.name}: both operands are the same value, which gets only one encoding")
            axis = PRODUCTS[node.target].index("k") - 2
            if isinstance(choice.b, dict):
                axis = (-3 - axis) % b.meta["val"].dim()  # integer scales run along N, block scales along K
            node.meta["quantization_annotation"] = QuantizationAnnotation(
                _annotated=True, allow_implicit_sharing=False, input_qspec_map={
                    a: self._spec(a, node, choice.a, -1, weight=False),
                    b: self._spec(b, node, choice.b, axis, weight=True)})
            node.meta["m2m_choice"] = choice
        return model

    def validate(self, model):
        layers = {site["layer"] for site in self.sites}
        unused = [pattern for patterns in self.policy.alternatives.values() for pattern in patterns
                  if not any(fnmatchcase(layer, pattern) for layer in layers)]
        if unused:
            raise FormatError(f"no matrix product is in a layer matching {unused}; the program has {sorted(layers)}")


def _fold_stored_operands(model):
    """Encode stored weights now, so the deployed program holds their codes and scales."""
    encoders = {block_scaled._block_encode._opoverload, float_storage._encode._opoverload}
    constant_fold(model, lambda node: node.target in {aten.all.default, float_storage._encode._opoverload} or (
        node.target is operator.getitem and node.args[0].target in encoders))
    for node in list(model.graph.nodes):
        if node.target is aten._assert_async.msg and node.args[0].op == "get_attr":
            if not getattr(model, node.args[0].target):
                raise FormatError(f"a stored weight cannot be encoded: {node.args[1]}")
            model.graph.erase_node(node)
    model.graph.eliminate_dead_code()
    model.recompile()


def _fuse(model, node, choice):
    """Replace a product of two decoded operands by one product of their codes."""
    decoded = node.args[:2]
    for value, operand, axis in zip(decoded, (choice.a, choice.b), (-1, PRODUCTS[node.target].index("k") - 2)):
        named = (operand.element, axis, operand.block) if operand.block else (operand.element,)
        if value.args[-len(named):] != named:
            raise FormatError(f"{node.name}: TorchAO encoded an operand as {value.args[1:]}, not as {named}")
    graph = model.graph
    codes, scales = [value.args[0] for value in decoded], [value.args[1] for value in decoded]
    linear = node.target is aten.linear.default
    source = node.meta["val"].dtype
    with graph.inserting_before(node):
        extra = {"a_scales": scales[0], "b_scales": scales[1], "block": choice.a.block} if choice.a.block else {}
        product = graph.call_function(block_scaled.matmul._opoverload, (
            *codes, choice.a.element, choice.b.element, choice.result), extra | {"transpose_b": linear})
        value = product
        if choice.result != source:
            value = graph.call_function(aten.to.dtype, (product, source))
        bias = (node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")) if linear else None
        if bias is not None:
            value = graph.call_function(aten.add.Tensor, (value, bias))
    for created in {product, value}:
        created.meta.update({key: node.meta[key] for key in ("nn_module_stack", "custom") if key in node.meta})
        carry_lineage(created, node, *decoded)
    node.replace_all_uses_with(value)
    graph.erase_node(node)


def quantize(model: torch.nn.Module, example_inputs: tuple[Any, ...], policy: Policy | Mapping[str, Any], *,
             calibration: Iterable[tuple[Any, ...]] | None = None,
             source: torch.export.ExportedProgram | None = None) -> tuple[torch.fx.GraphModule, dict[str, Any]]:
    """Return the deployed program and a report with the formats of every matrix product.

    The deployed program computes the encoded arithmetic itself, so its outputs are the goldens of the capture.
    ``source`` is the export to quantize when the caller already has one.
    """
    policy = policy if isinstance(policy, Policy) else Policy(policy)
    exported = torch.export.export(model.eval(), tuple(example_inputs)) if source is None else source
    graph = exported.module()
    spell_attention(graph)
    quantizer = FormatQuantizer(policy)
    prepared = prepare_pt2e(graph, quantizer)
    with torch.no_grad():
        for sample in calibration if calibration is not None else [example_inputs]:
            prepared(*sample)
    converted = convert_pt2e(prepared)
    fused = integers = 0
    for node in list(converted.graph.nodes):
        if (choice := node.meta.get("m2m_choice")) is None or node.target not in PRODUCTS:
            continue
        if isinstance(choice.a, dict):
            integers += 1
        else:
            _fuse(converted, node, choice)
            fused += 1
    expected = sum(site["formats"] is not None for site in quantizer.sites)
    if fused + integers != expected:
        raise FormatError(f"TorchAO converted {fused + integers} of {expected} annotated products")
    _fold_stored_operands(converted)
    if integers:
        converted, stats = integerize_pt2e(converted, tuple(example_inputs))
        if stats["quantized_contractions_integerized"] != integers:
            raise FormatError(f"integer products left in floating point: {stats['refusals']}")
    drop_unused_graph_state(converted)
    allow_exported_model_train_eval(converted)
    converted.graph.lint()
    converted.recompile()
    return converted, {"policy": policy.body, "sites": quantizer.sites}
