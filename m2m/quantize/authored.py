"""Apply explicit numerical contracts that TorchAO's affine quantizer cannot express."""

import operator
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch._library.custom_ops import CustomOpDef
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node, map_arg
from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, Quantizer

from m2m.coverage import carry_lineage, seed_lineage, signature
from m2m.export import copy_exported_program


@dataclass(frozen=True)
class AuthoredRule:
    """Bind an exact functional overload to an authored, exportable tensor operation.

    `check` returns a refusal reason or `None` after checking operand metadata
    against the bound contract. A replacement takes the original operation's
    arguments and must preserve its output shapes. Specify `result_dtype`, one
    per result, to declare an intentional output dtype change. `bind`, if
    given, returns the operation for one admitted site in place of
    `replacement`, which may then be `None`, so each site can close over its
    own frozen parameters.
    """

    operator: torch._ops.OpOverload
    replacement: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]] | None
    check: Callable[[Node], str | None]
    name: str
    result_dtype: torch.dtype | tuple[torch.dtype, ...] | None = None
    bind: Callable[[Node], Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]] | None = None


class AuthoredQuantizer(Quantizer):
    """Use TorchAO annotation to select sites for a custom FX rewrite.

    No affine observer specs are attached. The target operation owns encoding,
    accumulation and readout, including any calibrated parameters it closes over.
    """

    def __init__(self, rules: Iterable[AuthoredRule]):
        self._rules = {}
        for rule in rules:
            if not isinstance(rule.operator, torch._ops.OpOverload):
                raise ValueError(f"{rule.operator}: specify an exact overload")
            if rule.operator._schema.is_mutable:
                raise ValueError(f"{rule.operator}: authored rules require a functional overload")
            if rule.replacement is None and rule.bind is None:
                raise ValueError(f"{rule.operator}: authored rules require a replacement or bind")
            if rule.operator in self._rules:
                raise ValueError(f"multiple authored rules for {rule.operator}")
            self._rules[rule.operator] = rule

    def annotate(self, model: GraphModule) -> GraphModule:
        for node in model.graph.nodes:
            if node.op != "call_function" or node.target not in self._rules:
                continue
            rule = self._rules[node.target]
            reason = self._refusal(node, rule)
            if reason is None:
                node.meta["quantization_annotation"] = QuantizationAnnotation(_annotated=True)
            node.meta["m2m_authored_annotation"] = {
                "site": node.name,
                "overload": str(node.target),
                "rule": rule.name,
                "status": "admitted" if reason is None else "refused",
                "reason": reason,
                "args": signature(node.args),
                "kwargs": signature(node.kwargs),
                "source_result": signature(node.meta.get("val")),
            }
        return model

    @staticmethod
    def _refusal(node: Node, rule: AuthoredRule) -> str | None:
        results = _results(node.meta.get("val"))
        if not results or not all(isinstance(result, FakeTensor) for result in results):
            return "every source result must be a tensor with export metadata"
        if node.meta.get("quantization_annotation") is not None:
            return "the site already has a TorchAO annotation"
        return rule.check(node)

    def validate(self, model: GraphModule) -> None:
        for node in model.graph.nodes:
            report = node.meta.get("m2m_authored_annotation")
            if report is None or report["status"] != "admitted":
                continue
            annotation = node.meta["quantization_annotation"]
            if not annotation._annotated or annotation.input_qspec_map or annotation.output_qspec:
                raise ValueError(f"{node.name}: authored replacement conflicts with affine annotation")

    def _materialize(self, model: GraphModule) -> list[dict]:
        sites = []
        for node in list(model.graph.nodes):
            if (report := node.meta.get("m2m_authored_annotation")) is None:
                continue
            sites.append(report)
            if report["status"] == "refused":
                continue
            rule = self._rules[node.target]
            source_value = node.meta["val"]
            if (reason := rule.check(node)) is not None:
                raise ValueError(f"{node.name}: {rule.name} does not accept the rewritten operands: {reason}")
            operation = rule.replacement if rule.bind is None else rule.bind(node)
            if isinstance(operation, CustomOpDef):
                # FX stores the registered dispatcher overload as its callable.
                operation = operation._opoverload

            args = map_arg(node.args, lambda operand: operand.meta["val"])
            kwargs = map_arg(node.kwargs, lambda operand: operand.meta["val"])
            sources = _results(source_value)
            with sources[0].fake_mode, torch.no_grad():
                actual = operation(*args, **kwargs)
            dtypes = rule.result_dtype or tuple(source.dtype for source in sources)
            dtypes = dtypes if isinstance(dtypes, tuple) else (dtypes,)
            results = _results(actual)
            if (isinstance(actual, tuple | list) != isinstance(source_value, tuple | list)
                    or len(results) != len(sources) or len(dtypes) != len(sources) or not all(
                        isinstance(result, FakeTensor) and result.fake_mode is source.fake_mode
                        and result.shape == source.shape and result.dtype == dtype and result.device == source.device
                        for result, source, dtype in zip(results, sources, dtypes))):
                expected = ", ".join(f"{dtype}{list(source.shape)} on {source.device}"
                                     for source, dtype in zip(sources, dtypes))
                raise ValueError(f"{node.name}: {rule.name} must return {expected}, got {signature(actual)}")
            with model.graph.inserting_before(node):
                if isinstance(operation, torch.nn.Module):
                    target = f"_m2m_authored_{node.name}"
                    if hasattr(model, target):
                        raise ValueError(f"{node.name}: the replacement module name {target} is already in use")
                    model.add_module(target, operation)
                    replacement = model.graph.call_module(target, node.args, node.kwargs)
                else:
                    replacement = model.graph.call_function(operation, node.args, node.kwargs)
            replacement.meta.update(node.meta, val=actual)
            report["status"] = "replaced"
            report["replacement"] = replacement.name
            report["result"] = signature(actual)
            node.replace_all_uses_with(replacement)
            model.graph.erase_node(node)
            for user in replacement.users:
                # Later rules check the rewritten operands of each selected result.
                if user.target is operator.getitem:
                    user.meta["val"] = results[user.args[1]]
                    carry_lineage(user, replacement)
        return sites


def _results(value):
    return tuple(value) if isinstance(value, tuple | list) else (value,)


def rewrite(
    source: torch.export.ExportedProgram, quantizer: AuthoredQuantizer
) -> tuple[GraphModule, list[dict]]:
    """Return the authored model and disposition of every candidate overload.

    Export the returned module and capture it as `as_authored` to persist
    its CPU execution and MLIR. A refusal is visible in the returned report.
    """
    graph = copy_exported_program(source)
    seed_lineage(graph, extra_targets={str(overload) for overload in quantizer._rules})
    model = quantizer.annotate(graph.module())
    quantizer.validate(model)
    sites = quantizer._materialize(model)
    if not any(site["status"] == "replaced" for site in sites):
        reasons = [site["reason"] for site in sites]
        raise ValueError(f"no candidate matched an authored quantization rule: {reasons or 'no matching overload'}")
    model.graph.lint()
    model.recompile()
    return model, sites
