"""An out-of-tree lowering can retain typed tuple results, tensor positions, and scalar arguments."""
import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from xdsl.dialects.tensor import CastOp
from xdsl.interpreter import Interpreter
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.utils.ptr import RawPtr, TypedPtr
from xdsl.ir import Dialect
from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, result_def
from xdsl.utils.exceptions import ParseError

from m2m import convert
from m2m.bundle import validate_bundle
from m2m.capture import CaptureError, capture
from m2m.ir.decompositions import DecompResult
from m2m.ir.text import parse_module
from m2m.workload import Program, Workload


library = torch.library.Library("m2m_test", "FRAGMENT")
library.define("reverse_pair(Tensor left, str tag, *, Tensor right) -> (Tensor, Tensor)")


@torch.library.impl(library, "reverse_pair", "CompositeExplicitAutograd")
def reverse_pair(left, tag, *, right):
    return right.clone(), left.clone()


@torch.library.register_fake("m2m_test::reverse_pair")
def fake_pair(left, tag, *, right):
    return torch.empty_like(right), torch.empty_like(left)


class _ReversePair(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.ops.m2m_test.reverse_pair(lhs, "both", right=rhs)


def _workload(tmp_path, monkeypatch, *programs):
    (tmp_path / "workload.toml").write_text('schema = "m2m.workload"\n')
    monkeypatch.setattr(Workload, "build", lambda self, *, seed: programs)
    return Workload("saved", tmp_path, "model:build", 0, {})


def _reload(path, exported):
    torch.export.save(exported, path)
    return torch.export.load(path)


def test_saved_capture_accepts_canonical_empty_tensor(tmp_path, monkeypatch):
    inputs = (torch.empty(2, 0, 3),)
    exported = _reload(tmp_path / "empty.pt2", torch.export.export(torch.nn.Identity(), inputs))
    workload = _workload(tmp_path, monkeypatch, Program("forward", exported, inputs))

    bundle = capture(workload, format="as_authored", out=tmp_path / "bundle")
    (program,) = validate_bundle(bundle)["programs"]
    assert program["arguments"][0]["shape"] == program["results"][0]["shape"] == [2, 0, 3]


def _tensor_bytes(value):
    return value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _pack_tensor(value, tensor_type):
    return ShapedArray(TypedPtr(RawPtr(bytearray(_tensor_bytes(value))), xtype=tensor_type.element_type),
                       list(value.shape))


def _load_tensor(directory, row, field):
    file = directory / row[field]
    if file.suffix == ".safetensors":
        return load_file(file)[row["key"]]
    with np.load(file) as archive:
        return torch.from_numpy(archive[row["key"]])


def _assert_saved_results(bundle, program, expected):
    directory = bundle / program["dir"]
    module = parse_module((directory / "model.mlir").read_text())
    interpreter = Interpreter(module)
    interpreter.register_implementations(FuncFunctions())
    entry = interpreter.get_op_for_symbol(program["entry"])
    inputs = tuple(_pack_tensor(_load_tensor(directory, row, "source"), arg.type)
                   for row, arg in zip(program["arguments"], entry.body.block.args, strict=True))
    actual = interpreter.call_op(entry, inputs)
    for row, result, reference in zip(program["results"], actual, expected, strict=True):
        golden = _load_tensor(directory, row, "golden")
        assert result.shape == list(golden.shape) == list(reference.shape)
        assert golden.dtype == reference.dtype
        assert bytes(result.data_ptr.raw.memoryview) == _tensor_bytes(golden) == _tensor_bytes(reference)


def test_external_multi_result_source_reaches_distinct_returns():
    def lower(operands, meta, name):
        assert name == "reverse_pair"
        assert meta["_fx_schema"].name == "m2m_test::reverse_pair"
        assert meta["_fx_args"][1] == "both"
        lhs, rhs = operands
        assert meta["_fx_ssa_args"] == {0: lhs, 2: rhs}
        assert meta["_fx_result_types"] == (rhs.type, lhs.type)
        return DecompResult(ops=[], result=rhs, results=[rhs, lhs], region_ids=[])

    args = torch.ones(3, dtype=torch.int32), torch.zeros(2, 4)
    result = convert(_ReversePair(), args, decompositions={"m2m_test.reverse_pair.default": lower})
    result.module.verify()
    assert result.opaque_calls == {}
    function = next(op for op in result.module.walk() if op.name == "func.func")
    assert list(function.body.block.last_op.operands) == list(function.body.block.args)[::-1]


@irdl_op_definition
class ReversePairOp(IRDLOperation):
    name = "m2m_test.reverse_pair"
    left = operand_def()
    right = operand_def()
    first = result_def()
    second = result_def()


def test_bundle_verifies_registered_provider_operations(tmp_path, monkeypatch):
    def lower(operands, meta, name):
        op = ReversePairOp.create(operands=operands, result_types=meta["_fx_result_types"])
        return DecompResult(ops=[op], result=op.first, results=list(op.results))

    dialect = Dialect("m2m_test", [ReversePairOp], [])
    inputs = (torch.tensor([0, 126, 254], dtype=torch.uint8), torch.ones(2))
    workload = _workload(tmp_path, monkeypatch, Program("forward", _ReversePair(), inputs))
    root = capture(workload, format="as_authored", out=tmp_path / "capture",
                   decompositions={"m2m_test.reverse_pair.default": lower}, dialects=(dialect,))
    (program,) = validate_bundle(root, dialects=(dialect,))["programs"]
    assert program["arguments"][0]["dtype"] == program["results"][1]["dtype"] == "ui8"
    assert "tensor<3xi8>" in (root / program["dir"] / "model.mlir").read_text()
    with pytest.raises(ParseError, match="Operation m2m_test.reverse_pair is not registered"):
        validate_bundle(root)


def test_external_rule_keeps_original_source_site_in_emitted_ir():
    source_sites = []

    def lower(operands, meta, name):
        source_sites.extend(meta["_original_sites"])
        lhs, rhs = operands
        casts = [CastOp(value, value.type) for value in (rhs, lhs)]
        values = [cast.dest for cast in casts]
        return DecompResult(ops=casts, result=values[0], results=values)

    args = (torch.ones(3, dtype=torch.int32), torch.zeros(2, 4))
    target = "m2m_test.reverse_pair.default"
    result = convert(torch.export.export(_ReversePair(), args), args, decompositions={target: lower})
    (site,) = result.original_aten_sites
    assert site["overload"] == target
    assert site["schema"] == str(torch.ops.m2m_test.reverse_pair.default._schema)
    assert site["args"][1] == "both"
    assert site["kwargs"]["right"]["shape"] == ["2", "4"]
    assert source_sites == [site["site"]]
    assert site["decomposed_nodes"] == ["reverse_pair", "getitem", "getitem_1"]
    casts = [op for op in result.module.walk() if isinstance(op, CastOp)]
    assert [[attr.data for attr in op.attributes["prov.original_sites"]] for op in casts] == [source_sites] * 2


@pytest.mark.parametrize("failure", ["missing", "swapped", "rewritten_types", "wrong_primary", "exception"])
def test_external_rule_refuses_invalid_result_abi(failure):
    def lower(operands, meta, name):
        lhs, rhs = operands
        if failure == "missing":
            return DecompResult(result=rhs)
        if failure == "rewritten_types":
            meta["_fx_result_types"] = (lhs.type, rhs.type)
        if failure in ("swapped", "rewritten_types"):
            return DecompResult(result=lhs, results=[lhs, rhs])
        if failure == "wrong_primary":
            return DecompResult(result=lhs, results=[rhs, lhs])
        raise TypeError("unsupported provider signature")

    args = (torch.ones(3, dtype=torch.int32), torch.zeros(2, 4))
    with pytest.raises(ValueError, match="Out-of-tree decomposition m2m_test.reverse_pair.default"):
        convert(_ReversePair(), args, decompositions={"m2m_test.reverse_pair.default": lower})


def test_capture_saved_authored_export_with_typed_rule(tmp_path, monkeypatch):
    class Dropout(torch.nn.Module):
        def forward(self, x):
            return torch.dropout(x, 0.0, False)

    class Authored(torch.nn.Module):
        def __init__(self, codes, exponents):
            super().__init__()
            self.register_buffer("codes", codes)
            self.register_buffer("exponents", exponents, persistent=False)
            self.dropout = Dropout()

        def forward(self, x):
            codes, exponents = torch.ops.m2m_test.reverse_pair(self.exponents, "raw", right=self.codes)
            return self.dropout(x), codes, exponents

    raw = torch.tensor([0, 128, 1, 56, 126, 255], dtype=torch.uint8)
    exponents = torch.tensor([-4, 2], dtype=torch.int32)
    args = (torch.tensor([-0.0, 1.0], dtype=torch.bfloat16),)
    source = torch.export.export(Authored(raw.view(torch.float8_e4m3fn), exponents), args,
                                 preserve_module_call_signature=("dropout",))
    restored = _reload(tmp_path / "authored.pt2", source)
    original_graph = str(restored.graph)
    original_signature = str(restored.graph_signature)
    workload = _workload(tmp_path, monkeypatch, Program("forward", restored, args))

    rejected = tmp_path / "unlowered"
    with pytest.raises(CaptureError, match="opaque calls"):
        capture(workload, format="as_authored", out=rejected)
    assert not rejected.exists()

    def lower(operands, meta, name):
        lhs, rhs = operands
        return DecompResult(ops=[], result=rhs, results=[rhs, lhs], region_ids=[])

    bundle = capture(workload, format="as_authored", out=tmp_path / "bundle",
                     decompositions={"m2m_test.reverse_pair.default": lower})
    (program,) = validate_bundle(bundle)["programs"]
    directory = bundle / program["dir"]
    weights = load_file(directory / "weights.safetensors")
    state = {row["target"]: weights[row["key"]] for row in program["arguments"] if row["kind"] == "buffer"}
    assert torch.equal(state["codes"].view(torch.uint8), raw)
    assert torch.equal(state["exponents"], exponents)
    expected = restored.module()(*args)
    assert list(map(_tensor_bytes, expected)) == list(map(_tensor_bytes, (args[0], raw, exponents)))
    _assert_saved_results(bundle, program, expected)
    assert str(restored.graph) == original_graph
    assert str(restored.graph_signature) == original_signature
    assert len(restored.module_call_graph) == 2
    assert torch.equal(restored.state_dict["codes"].view(torch.uint8), raw)
    assert torch.equal(restored.constants["exponents"], exponents)


@pytest.mark.parametrize("kind", ["buffer", "parameter", "input"])
def test_saved_export_with_mutation_is_refused_before_replay(tmp_path, monkeypatch, kind):
    class Mutates(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "buffer":
                self.register_buffer("value", torch.zeros(2))
            elif kind == "parameter":
                self.value = torch.nn.Parameter(torch.zeros(2), requires_grad=False)

        def forward(self, x):
            value = x if kind == "input" else self.value
            return value.add_(1)

    args = (torch.ones(2),)
    source = _reload(tmp_path / "mutates.pt2", torch.export.export(Mutates(), args))
    live_bytes = (args[0] if kind == "input" else source.state_dict["value"]).view(torch.uint8)
    original_bytes = live_bytes.clone()
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    out = tmp_path / "bundle"
    with pytest.raises(CaptureError, match="mutations"):
        capture(workload, format="as_authored", out=out)
    assert not out.exists()
    assert torch.equal(live_bytes, original_bytes)


def test_saved_export_captures_writes_through_a_private_view(tmp_path, monkeypatch):
    class LocalWrites(torch.nn.Module):
        def forward(self, x):
            local = x.clone()
            local[1:3].copy_(x[:2])
            return local.add_(1)

    args = (torch.arange(4, dtype=torch.float32),)
    source = _reload(tmp_path / "local.pt2", torch.export.export(LocalWrites(), args))
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    bundle = capture(workload, format="as_authored", out=tmp_path / "bundle")
    (program,) = validate_bundle(bundle)["programs"]
    directory = bundle / program["dir"]
    assert "tensor.insert_slice" in (directory / "model.mlir").read_text()
    (output,) = program["results"]
    assert _tensor_bytes(_load_tensor(directory, output, "golden")) == _tensor_bytes(torch.tensor([1., 1., 2., 4.]))
    assert torch.equal(args[0], torch.arange(4, dtype=torch.float32))


@pytest.mark.parametrize("partial_write", [False, True])
def test_saved_export_refuses_reads_of_uninitialized_private_storage(tmp_path, monkeypatch, partial_write):
    class LocalWrites(torch.nn.Module):
        def forward(self, x):
            local = torch.empty_like(x)
            if partial_write:
                local[1:3].copy_(x[:2])
            return local.add_(x)

    args = (torch.arange(4, dtype=torch.float32),)
    source = _reload(tmp_path / "local.pt2", torch.export.export(LocalWrites(), args))
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    out = tmp_path / "bundle"
    with pytest.raises(CaptureError, match="uninitialized replay storage"):
        capture(workload, format="as_authored", out=out)
    assert not out.exists()


@pytest.mark.parametrize(("left_end", "right_start", "right_end", "complete"), [
    (3, 3, 6, True),
    (2, 3, 6, False),
    (4, 2, 6, True),
    (4, 2, 5, False),
], ids=["complementary", "gap", "overlap", "overlap-with-gap"])
def test_saved_export_checks_union_of_private_writes(tmp_path, monkeypatch,
                                                    left_end, right_start, right_end, complete):
    class LocalWrites(torch.nn.Module):
        def forward(self, x):
            local = torch.empty_like(x)
            local[:, :left_end].copy_(x[:, :left_end])
            local[:, right_start:right_end].copy_(x[:, right_start:right_end])
            return local.add_(1)

    args = (torch.arange(12, dtype=torch.float32).view(2, 6),)
    source = _reload(tmp_path / "local.pt2", torch.export.export(LocalWrites(), args))
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    out = tmp_path / "bundle"
    if not complete:
        with pytest.raises(CaptureError, match="add_ reads potentially uninitialized replay storage"):
            capture(workload, format="as_authored", out=out)
        assert not out.exists()
        return

    bundle = capture(workload, format="as_authored", out=out)
    (program,) = validate_bundle(bundle)["programs"]
    (output,) = program["results"]
    golden = _load_tensor(bundle / program["dir"], output, "golden")
    assert torch.equal(golden, args[0] + 1)


def test_saved_export_asserts_metadata_on_fresh_storage(tmp_path, monkeypatch):
    class AssertsMetadata(torch.nn.Module):
        def forward(self, x):
            local = torch.empty_like(x)
            torch.ops.aten._assert_tensor_metadata.default(local, dtype=torch.float32,
                                                           device=torch.device("cpu"), layout=torch.strided)
            return local.copy_(x).add_(1)

    args = (torch.arange(4, dtype=torch.float32),)
    source = _reload(tmp_path / "local.pt2", torch.export.export(AssertsMetadata(), args))
    assert any(node.target is torch.ops.aten._assert_tensor_metadata.default for node in source.graph.nodes)
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    bundle = capture(workload, format="as_authored", out=tmp_path / "bundle")
    (program,) = validate_bundle(bundle)["programs"]
    (output,) = program["results"]
    golden = _load_tensor(bundle / program["dir"], output, "golden")
    assert torch.equal(golden, args[0] + 1)


@pytest.mark.parametrize(("factory", "allocation", "message"), [
    (lambda x: torch.empty((2,)), torch.ops.aten.empty.memory_format, "clone reads potentially"),
    (lambda x: x.new_empty((2,)), torch.ops.aten.new_empty.default, "clone reads potentially"),
    (lambda x: torch.empty_strided((2,), (1,)), torch.ops.aten.empty_strided.default, "empty_strided may create"),
    (lambda x: x.new_empty_strided((2,), (1,)), torch.ops.aten.new_empty_strided.default,
     "new_empty_strided may create"),
    (lambda x: torch.ops.aten.empty_permuted.default((2,), (0,)), torch.ops.aten.empty_permuted.default,
     "empty_permuted may create"),
    (lambda x: torch.ops.aten.resize.default(x[:1].clone(), (2,)), torch.ops.aten.resize.default,
     "resize may create"),
], ids=["empty", "new_empty", "empty_strided", "new_empty_strided", "empty_permuted", "resize"])
def test_saved_export_refuses_clone_of_uninitialized_storage(tmp_path, monkeypatch, factory, allocation, message):
    class LocalWrites(torch.nn.Module):
        def forward(self, x):
            return factory(x).clone().add_(x)

    args = (torch.arange(2, dtype=torch.float32),)
    source = _reload(tmp_path / "local.pt2", torch.export.export(LocalWrites(), args))
    assert any(node.target is allocation for node in source.graph.nodes)
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    out = tmp_path / "bundle"
    with pytest.raises(CaptureError, match=f"{message} uninitialized replay storage"):
        capture(workload, format="as_authored", out=out)
    assert not out.exists()


@pytest.mark.parametrize("operation", ["add_", "batch_norm"])
def test_saved_export_refuses_layout_dependent_input_mutation(tmp_path, monkeypatch, operation):
    class Mutates(torch.nn.Module):
        def forward(self, x):
            view = x.reshape(-1)
            if operation == "add_":
                return view.add_(1)
            return torch.nn.functional.batch_norm(torch.ones(2, 6), view, torch.ones_like(view), training=True)

    recorded = torch.zeros(2, 3).t()
    live = torch.zeros(recorded.shape)
    source = _reload(tmp_path / "mutates.pt2", torch.export.export(Mutates(), (recorded,)))
    args = (live,)
    for export in (source, convert(source, args).exported_program):
        signature = export.graph_signature
        assert not (signature.parameters_to_mutate or signature.buffers_to_mutate or signature.user_inputs_to_mutate)

    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    out = tmp_path / "bundle"
    original_bytes = live.view(torch.uint8).clone()
    with pytest.raises(CaptureError, match="mutations"):
        capture(workload, format="as_authored", out=out)
    assert torch.equal(live.view(torch.uint8), original_bytes)
    assert not out.exists()


@pytest.mark.parametrize("layout, reason", [
    ("contiguous", None),
    ("oversized", None),
    ("oversized_as_strided", None),
    ("overlap", "storage overlapping input 0"),
    ("dropout_as_strided", "nonzero storage offset"),
    ("expanded", "noncanonical strides"),
    ("negative", "a lazy negative"),
    ("private_mapping", "file-mapped"),
])
def test_saved_export_requires_bundle_input_layout(tmp_path, monkeypatch, layout, reason):
    class ReadsStorage(torch.nn.Module):
        def forward(self, x, other):
            if layout == "dropout_as_strided":
                x = torch.ops.aten.dropout.default(x, 0., False)
            if layout == "contiguous" or layout.endswith("_as_strided"):
                x = x.as_strided((3,), (1,), 0)
            return x, other

    source = _reload(tmp_path / "read.pt2", torch.export.export(ReadsStorage(), (torch.ones(3), torch.zeros(3))))
    storage = torch.tensor([10., 20., 30., 40., 50., 60., 70.])
    if layout == "private_mapping":
        mapped = tmp_path / "private.bin"
        mapped.write_bytes(bytes(12))
        value = torch.from_numpy(np.memmap(mapped, dtype=np.float32, mode="c"))
    else:
        value = {
            "contiguous": torch.tensor([-0., 20., 30.]),
            "overlap": storage[:3],
            "dropout_as_strided": storage[1:4],
            "expanded": storage[:1].expand(3),
            "oversized": storage[:3],
            "oversized_as_strided": storage[:3],
            "negative": torch._neg_view(storage[:3].clone()),
        }[layout]
    other = {"dropout_as_strided": storage[4:], "overlap": storage[:3]}.get(layout, torch.zeros(3))
    args = (value, other)
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))

    out = tmp_path / "bundle"
    if reason:
        with monkeypatch.context() as patch:
            patch.setattr("m2m.capture._convert_exported_program", lambda *a, **kw: pytest.fail("converted"))
            patch.setattr(type(source), "module", lambda self: pytest.fail("replayed"))
            index = 1 if layout == "overlap" else 0
            with pytest.raises(CaptureError, match=f"input {index} has {reason}"):
                capture(workload, format="as_authored", out=out)
        assert not out.exists()
    else:
        bundle = capture(workload, format="as_authored", out=out)
        (program,) = validate_bundle(bundle)["programs"]
        _assert_saved_results(bundle, program, source.module()(*args))


@pytest.mark.parametrize("scenario", ["independent", "changed_by_previous"])
def test_saved_export_refuses_noncanonical_singleton_stride(tmp_path, monkeypatch, scenario):
    class ConvRead(torch.nn.Module):
        def forward(self, x, weight):
            return torch.nn.functional.conv2d(x, weight).as_strided((1, 3, 2, 2), (12, 4, 2, 1), 0)

    class ChangeLayout(torch.nn.Module):
        def forward(self, x):
            x.set_(x.to(memory_format=torch.channels_last))
            return x.sum()

    x = torch.arange(4.).reshape(1, 1, 2, 2)
    weight = torch.tensor([1., 10., 100.]).reshape(3, 1, 1, 1)
    source = _reload(tmp_path / "conv.pt2", torch.export.export(ConvRead(), (x, weight)))
    channels_last = x.to(memory_format=torch.channels_last)
    assert channels_last.is_contiguous() and channels_last.stride() == (4, 1, 2, 1)
    assert not torch.equal(source.module()(x, weight), source.module()(channels_last, weight))
    programs = []
    if scenario == "changed_by_previous":
        programs.append(Program("first", ChangeLayout(), (x,)))
    else:
        programs.append(Program("first", source, (x, weight)))
    value = x if scenario == "changed_by_previous" else channels_last
    programs.append(Program("forward", source, (value, weight)))
    monkeypatch.setattr("m2m.capture._copy_saved_export", lambda *a: pytest.fail("copied saved export"))
    workload = _workload(tmp_path, monkeypatch, *programs)
    out = tmp_path / "bundle"
    with pytest.raises(CaptureError, match=r"^forward: input 0 has noncanonical strides \(4, 1, 2, 1\)$"):
        capture(workload, format="as_authored", out=out)
    assert not out.exists()


@pytest.mark.parametrize("kind, allow_opaque, observer", [
    (kind, True, None) for kind in ("input", "parameter", "buffer")
] + [("input", False, None), ("buffer", True, "numpy"), ("input", True, "mapping")])
def test_saved_export_isolates_onednn_sum_accumulator(tmp_path, monkeypatch, kind, allow_opaque, observer):
    if not torch.backends.mkldnn.is_available():
        pytest.skip("requires oneDNN")

    class QuantizedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "parameter":
                self.acc = torch.nn.Parameter(torch.zeros(2, 4), requires_grad=False)
            elif kind == "buffer":
                self.register_buffer("acc", torch.zeros(2, 4))

        def forward(self, acc, x, weight, scales, zero_points):
            packed = torch.ops.onednn.qlinear_prepack(weight, [2, 4])
            linear = torch.ops.onednn.qlinear_pointwise.binary(
                x, 1., 0, packed, scales, zero_points, getattr(self, "acc", acc), None,
                1., 0, torch.float32, 1., 0, "sum", 1., "none", [0.0], "",
            )
            return (linear, acc + 1) if observer else linear

    dtype = torch.int8 if allow_opaque else torch.uint8
    args = (torch.zeros(2, 4), torch.ones(2, 4, dtype=dtype), torch.ones(4, 4, dtype=torch.int8),
            torch.ones(4), torch.zeros(4, dtype=torch.int32))
    with torch.library._scoped_library("onednn", "FRAGMENT") as library:
        @torch.library.register_fake("onednn::qlinear_prepack", lib=library)
        def fake_prepack(weight, x_shape):
            return torch.empty_like(weight)

        archive = tmp_path / "sum.pt2"
        source = _reload(archive, torch.export.export(QuantizedLinear(), args))
        live = args[0] if kind == "input" else source.state_dict["acc"]
        if observer == "numpy":
            args = (torch.from_numpy(live.numpy()), *args[1:])
        elif observer == "mapping":
            mapped = str(tmp_path / "shared.bin")
            live = torch.from_file(mapped, shared=True, size=8).reshape(2, 4)
            args = (live, *args[1:])
        original_bytes = live.view(torch.uint8).clone()
        signature = source.graph_signature
        assert not (signature.parameters_to_mutate or signature.buffers_to_mutate or signature.user_inputs_to_mutate)

        workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
        out = tmp_path / "bundle"
        if observer:
            reason = {"numpy": "storage overlapping", "mapping": "input 0 has file-mapped"}
            monkeypatch.setattr("m2m.capture._convert_exported_program", lambda *a, **kw: pytest.fail("converted"))
            monkeypatch.setattr(type(source), "module", lambda self: pytest.fail("replayed"))
            with pytest.raises(CaptureError, match=reason[observer]):
                capture(workload, format="as_authored", out=out, allow_opaque=True)
            assert not out.exists()
        elif allow_opaque:
            capture(workload, format="as_authored", out=out, allow_opaque=True)
            (program,) = validate_bundle(out, allow_opaque=True)["programs"]
            directory = out / program["dir"]
            reference = torch.export.load(archive).module()(*(arg.clone() for arg in args))
            assert torch.all(reference == 4)
            golden = _load_tensor(directory, program["results"][0], "golden")
            assert _tensor_bytes(golden) == _tensor_bytes(reference)
            (acc,) = [row for row in program["arguments"] if row["kind"] == kind
                      and (row["name"] if kind == "input" else row["target"]) == "acc"]
            stored = _load_tensor(directory, acc, "source")
            assert torch.equal(stored.view(torch.uint8), original_bytes)
        else:
            with pytest.raises(CaptureError, match="opaque calls"):
                capture(workload, format="as_authored", out=out)
            assert not out.exists()
        assert torch.equal(live.view(torch.uint8), original_bytes)


def test_saved_export_refuses_embedding_renorm_with_opaque_calls_allowed(tmp_path, monkeypatch):
    class Renorm(torch.nn.Module):
        def forward(self, weight, index):
            return torch.ops.aten._no_grad_embedding_renorm_.default(weight, index, 1., 2.)

    args = (torch.ones(4, 4), torch.tensor([0]))
    source = _reload(tmp_path / "renorm.pt2", torch.export.export(Renorm(), args))
    original_bytes = args[0].view(torch.uint8).clone()
    workload = _workload(tmp_path, monkeypatch, Program("forward", source, args))
    out = tmp_path / "bundle"
    with pytest.raises(CaptureError, match="mutations"):
        capture(workload, format="as_authored", out=out, allow_opaque=True)
    assert torch.equal(args[0].view(torch.uint8), original_bytes)
    assert not out.exists()


def test_saved_export_keeps_builtin_placeholder_name(tmp_path):
    inputs = (torch.ones(2, 3),)
    source = torch.export.export(torch.nn.Linear(3, 2), inputs)
    restored = _reload(tmp_path / "linear.pt2", source)
    (user_input,) = restored.graph_signature.user_inputs
    assert user_input == "input"
    result = convert(restored, inputs)
    assert result.arguments[-1].name == user_input
    assert restored.graph_signature.user_inputs == (user_input,)


def test_saved_capture_refuses_reads_outside_serialized_bytes(tmp_path, monkeypatch):
    class Tail(torch.nn.Module):
        def forward(self, x):
            return x.as_strided((2,), (1,), 2)

    x = torch.arange(4.)[:2]
    exported = _reload(tmp_path / "tail.pt2", torch.export.export(Tail(), (x,)))
    assert torch.equal(exported.module()(x), torch.tensor([2., 3.]))
    workload = _workload(tmp_path, monkeypatch, Program("forward", exported, (x,)))
    with pytest.raises(CaptureError, match=r"forward: .*outside serialized tensor bytes"):
        capture(workload, format="as_authored", out=tmp_path / "bundle", allow_opaque=True)
