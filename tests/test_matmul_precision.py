"""Matmul reductions use f32 opmath for half inputs and initialized accumulators."""

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from m2m.ir.decompositions import (
    _cast_tensor,
    decompose_bmm,
    decompose_matmul,
    decompose_mm,
)


def _case(form, k=4096):
    return {
        "rank2": ((2, k), (k, 3)),
        "mm": ((2, k), (k, 3)),
        "bmm": ((2, 2, k), (2, k, 3)),
        "batched": ((1, 2, 2, k), (1, 2, k, 3)),
        "broadcast": ((2, 2, k), (k, 3)),
    }[form]


def _inputs(form, dtype, pattern):
    k = {"long": 4096, "products": 2, "empty": 0}[pattern]
    shapes = _case(form, k)
    a, b = (torch.ones(s, dtype=dtype) for s in shapes)
    if pattern == "products":
        epsilon = 2 ** (-7 if dtype == torch.bfloat16 else -10)
        a[..., 0] = 1 + epsilon
        b[..., 0, :] = 1 + epsilon
        b[..., 1, :] = -(1 + 2 * epsilon)
    return a, b


def _module(form, dtype, elem, *, native=False, pattern="long"):
    inputs = _inputs(form, dtype, pattern)
    shapes = [tuple(x.shape) for x in inputs]
    expected = torch.matmul(*inputs)
    types = [builtin.TensorType(builtin.f32 if native else elem, s) for s in shapes]
    block = Block(arg_types=types)
    operands = list(block.args)
    if native and elem != builtin.f32:
        operands = []
        for value, shape in zip(block.args, shapes):
            ops, result = _cast_tensor(value, shape, elem)
            block.add_ops(ops)
            operands.append(result)
    result = ({"bmm": decompose_bmm, "mm": decompose_mm}.get(form, decompose_matmul))(
        operands, {"val": expected}, "matmul"
    )
    block.add_ops(result.ops)
    out = result.result
    if native and elem != builtin.f32:
        ops, out = _cast_tensor(out, list(expected.shape), builtin.f32)
        block.add_ops(ops)
    block.add_op(func.ReturnOp(out))
    function = func.FuncOp("forward", (types, [out.type]), Region(block))
    function.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    module = builtin.ModuleOp([function])
    module.verify()
    return module, expected


@pytest.mark.parametrize(
    "dtype,elem",
    [
        (torch.bfloat16, builtin.bf16),
        (torch.float16, builtin.f16),
        (torch.float32, builtin.f32),
    ],
    ids=["bf16", "f16", "f32"],
)
@pytest.mark.parametrize("form", ["rank2", "mm", "bmm", "batched", "broadcast"])
def test_reduction_uses_f32_and_zero_init(form, dtype, elem):
    module, _ = _module(form, dtype, elem)
    for op in module.walk():
        if op.name in ("arith.mulf", "arith.addf"):
            assert op.results[0].type == builtin.f32
        if op.name == "linalg.matmul" or (
            op.name == "linalg.generic"
            and any(x.data.value == "reduction" for x in op.iterator_types)
        ):
            assert op.outputs[0].owner.name == "tensor.splat"
    assert sum(op.name == "arith.truncf" for op in module.walk()) == int(
        elem != builtin.f32
    )


def _descriptor(a):
    rank = a.ndim

    class Descriptor(ctypes.Structure):
        _fields_ = [
            ("allocated", ctypes.c_void_p),
            ("aligned", ctypes.c_void_p),
            ("offset", ctypes.c_int64),
            ("sizes", ctypes.c_int64 * rank),
            ("strides", ctypes.c_int64 * rank),
        ]

    return Descriptor(
        a.ctypes.data,
        a.ctypes.data,
        0,
        (ctypes.c_int64 * rank)(*a.shape),
        (ctypes.c_int64 * rank)(*(s // a.itemsize for s in a.strides)),
    )


@pytest.mark.parametrize(
    "dtype,elem",
    [
        (torch.bfloat16, builtin.bf16),
        (torch.float16, builtin.f16),
        (torch.float32, builtin.f32),
    ],
    ids=["bf16", "f16", "f32"],
)
@pytest.mark.parametrize("form", ["rank2", "mm", "bmm", "batched", "broadcast"])
@pytest.mark.parametrize("pattern", ["long", "products", "empty"])
def test_native_long_reduction_matches_torch(tmp_path, form, dtype, elem, pattern):
    module, expected = _module(form, dtype, elem, native=True, pattern=pattern)
    arrays = [
        np.ascontiguousarray(x.float().numpy()) for x in _inputs(form, dtype, pattern)
    ] + [np.full(tuple(expected.shape), np.nan, dtype=np.float32)]
    _execute(tmp_path, module, arrays)
    np.testing.assert_array_equal(arrays[-1], expected.float().numpy())


def _execute(tmp_path, module, arrays):
    translate = os.environ.get("MERLIN_MLIR_TRANSLATE") or shutil.which(
        "mlir-translate"
    )
    clang = os.environ.get("MERLIN_CLANG") or shutil.which("clang")
    if not translate or not clang:
        pytest.skip("native matmul tests require LLVM tools")
    opt = str(Path(translate).with_name("mlir-opt"))
    if not shutil.which(opt):
        pytest.skip("native matmul tests require mlir-opt")
    src = tmp_path / "model.mlir"
    low = tmp_path / "llvm.mlir"
    ll = tmp_path / "model.ll"
    so = tmp_path / "model.so"
    src.write_text(str(module))
    pipeline = (
        "builtin.module(one-shot-bufferize{bufferize-function-boundaries},"
        "buffer-results-to-out-params{modify-public-functions},convert-linalg-to-loops,"
        "expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-math-to-llvm,"
        "convert-math-to-libm,convert-arith-to-llvm,finalize-memref-to-llvm,"
        "convert-func-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)"
    )
    subprocess.run(
        [opt, str(src), "--pass-pipeline=" + pipeline, "-o", str(low)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [translate, "--mlir-to-llvmir", str(low), "-o", str(ll)],
        check=True,
        capture_output=True,
        text=True,
    )
    runner = Path(translate).resolve().parents[1] / "lib"
    subprocess.run(
        [clang, "-O2", "-fPIC", "-shared", str(ll), "-lm",
         f"-L{runner}", "-lmlir_c_runner_utils", f"-Wl,-rpath,{runner}", "-o", str(so)],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(so))
    entry = library._mlir_ciface_forward
    entry.argtypes = [ctypes.c_void_p] * len(arrays)
    entry.restype = None
    desc = [_descriptor(a) for a in arrays]
    entry(*(ctypes.byref(d) for d in desc))


class _OrderedMatmul(torch.nn.Module):
    def forward(self, lhs, rhs):
        from m2m import ordered_matmul

        return ordered_matmul(lhs, rhs)


@pytest.mark.parametrize("batch", [(), (2, 1), (2, 2, 1)])
def test_ordered_matmul_source_and_native_preserve_rounding(tmp_path, batch):
    from m2m import convert

    tiny = 2.0**-149
    # First row crosses the downstream integer rounding tie only with fusion.
    # The second row tests a double-rounding midpoint and the third tests K order.
    lhs = torch.tensor([[-0.5, 1 + 2.0**-23, 0], [tiny, 97 / 64, 0], [1e20, 1, -1e20]])
    rhs = torch.tensor([[1.0, 1.0], [1 - 2.0**-24, 172961 / 2.0**18], [1.0, 1.0]])
    lhs = lhs.expand(*batch, -1, -1).clone()
    rhs = rhs.expand(*batch, -1, -1).contiguous()
    for index in np.ndindex(batch):
        if any(index):
            lhs[index] += np.ravel_multi_index(index, batch)
    model = _OrderedMatmul()
    expected = model(lhs, rhs)
    first = (0,) * len(batch)
    assert torch.round(expected[first][0, 0]) == 1
    assert expected[first][1, 1] == 1 + 2.0**-23
    assert expected[first][2, 1] == 0
    assert torch.round((lhs[first][0, :] * rhs[first][:, 0]).sum()) == 0
    assert (lhs[first][1, :].double() * rhs[first][:, 1].double()).sum().float() == 1

    imported = convert(model, (lhs, rhs))
    assert imported.opaque_calls == {}
    assert imported.aten_ops == {"m2m_math.ordered_matmul.default": 1}
    loop, = (op for op in imported.module.walk() if op.name == "scf.for")
    assert [op.name for op in loop.body.block.ops] == ["tensor.extract", "tensor.extract", "math.fma", "scf.yield"]
    torch.testing.assert_close(imported.exported_program.module()(lhs, rhs), expected, rtol=0, atol=0)
    source = tmp_path / "source.pt2"
    torch.export.save(imported.exported_program, source)
    torch.testing.assert_close(torch.export.load(source).module()(lhs, rhs), expected, rtol=0, atol=0)

    function = next(op for op in imported.module.ops if op.name == "func.func")
    function.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    actual = np.full(tuple(expected.shape), np.nan, dtype=np.float32)
    _execute(tmp_path, imported.module, [lhs.numpy(), rhs.numpy(), actual])
    np.testing.assert_array_equal(actual.view(np.uint32), expected.numpy().view(np.uint32))


@pytest.mark.parametrize("k", [0, 1])
def test_ordered_matmul_empty_and_nonfinite(tmp_path, k):
    from m2m import convert, ordered_matmul

    lhs = torch.tensor([[0.0], [-0.0], [float("inf")], [float("nan")], [1.0]])[:, :k].contiguous()
    rhs = torch.tensor([[1.0, 0.0, -1.0]])[:k].contiguous()
    actual = ordered_matmul(lhs, rhs)
    expected = torch.zeros(5, 3) if k == 0 else torch.tensor([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [float("inf"), float("nan"), -float("inf")],
        [float("nan"), float("nan"), float("nan")],
        [1.0, 0.0, -1.0],
    ])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert not torch.signbit(actual[expected == 0]).any()

    imported = convert(_OrderedMatmul(), (lhs, rhs))
    function = next(op for op in imported.module.ops if op.name == "func.func")
    function.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    native = np.full(tuple(expected.shape), np.nan, dtype=np.float32)
    _execute(tmp_path, imported.module, [lhs.numpy(), rhs.numpy(), native])
    np.testing.assert_array_equal(native, expected.numpy())
    assert not np.signbit(native[expected.numpy() == 0]).any()


@pytest.mark.parametrize(("lhs", "rhs", "message"), [
    (torch.zeros(2), torch.zeros(2, 1), "rank at least two"),
    (torch.zeros(2, 1, 2), torch.zeros(1, 2, 1), "matching batch and reduction dimensions"),
    (torch.zeros(1, 2), torch.zeros(3, 1), "matching batch and reduction dimensions"),
    (torch.zeros(1, 2, dtype=torch.float64), torch.zeros(2, 1), "strided FP32 CPU operands"),
])
def test_ordered_matmul_rejects_unsupported_operands(lhs, rhs, message):
    from m2m import ordered_matmul
    from torch._subclasses.fake_tensor import FakeTensorMode

    with pytest.raises(ValueError, match=message):
        ordered_matmul(lhs, rhs)
    with FakeTensorMode() as mode:
        fake_lhs, fake_rhs = mode.from_tensor(lhs), mode.from_tensor(rhs)
        with pytest.raises(ValueError, match=message):
            ordered_matmul(fake_lhs, fake_rhs)


@pytest.mark.parametrize("batched", [False, True])
def test_widened_integer_product(tmp_path, batched):
    from m2m import convert

    class Widened(torch.nn.Module):
        def forward(self, a, b):
            mul = torch.bmm if batched else torch.mm
            return mul(a.to(torch.int32), b.to(torch.int32))

    lhs = torch.tensor([[-128, 127, 1], [0, -1, 127]], dtype=torch.int8)
    rhs = lhs.T.contiguous()
    if batched:
        lhs, rhs = torch.stack((lhs, lhs.flip([0]))), torch.stack((rhs, rhs.flip([1])))
    expected = Widened()(lhs, rhs)
    module = convert(Widened(), (lhs, rhs)).module
    module.verify()
    function = next(op for op in module.ops if op.name == "func.func")
    function.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    arrays = [lhs.numpy(), rhs.numpy(), np.zeros_like(expected.numpy())]
    _execute(tmp_path, module, arrays)
    np.testing.assert_array_equal(arrays[-1], expected.numpy())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("form", ["rank2", "mm", "bmm", "batched", "broadcast"])
def test_exported_half_matmul_keeps_wide_reduction(dtype, form):
    import m2m

    class Model(torch.nn.Module):
        def forward(self, a, b):
            if form == "mm":
                return torch.mm(a, b)
            if form == "bmm":
                return torch.bmm(a, b)
            return torch.matmul(a, b)

    result = m2m.convert(
        Model(),
        tuple(torch.ones(s, dtype=dtype) for s in _case(form, 8)),
    )
    contractions = [
        op
        for op in result.module.walk()
        if op.name == "linalg.matmul"
        or (
            op.name == "linalg.generic"
            and any(x.data.value == "reduction" for x in op.iterator_types)
        )
    ]
    assert contractions
    assert all(op.results[0].type.element_type == builtin.f32 for op in contractions)


@pytest.mark.parametrize(
    "dtype,batch,types,extensions",
    [
        (torch.int8, 2, ["i8", "i8"], ["arith.extsi", "arith.extsi"]),
        (torch.int8, 1, ["i8", "i8"], ["arith.extsi", "arith.extsi"]),
        (torch.int32, 2, ["i32", "i32"], []),
        (torch.uint8, 2, ["i8", "i8"], ["arith.extui", "arith.extui"]),
    ],
)
def test_batched_matmul_recovers_exact_extensions(tmp_path, dtype, batch, types, extensions):
    from m2m import convert

    class Widened(torch.nn.Module):
        def forward(self, a, b):
            return torch.ops.aten.matmul.default(a.int(), b.int())

    lhs = (torch.arange(batch * 12, dtype=torch.int32) * 37 - 257).reshape(batch, 3, 4).to(dtype)
    rhs = (torch.arange(40, dtype=torch.int32) * 17 - 128).reshape(2, 4, 5).to(dtype)
    module = convert(Widened(), (lhs, rhs)).module
    module.verify()
    dot, = [op for op in module.walk() if op.name == "linalg.generic"
            and any(i.data.value == "reduction" for i in op.iterator_types)]
    assert [str(v.type.element_type) for v in dot.inputs] == types
    assert [op.name for op in dot.body.block.ops if op.name.startswith("arith.ext")] == extensions
    function = next(op for op in module.ops if op.name == "func.func")
    function.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    expected = Widened()(lhs, rhs).numpy()
    arrays = [lhs.numpy(), rhs.numpy(), np.zeros_like(expected)]
    _execute(tmp_path, module, arrays)
    np.testing.assert_array_equal(arrays[-1], expected)


@pytest.mark.parametrize("name", ["addmv", "addbmm", "linear", "einsum", "_sparse_mm", "mv", "dot"])
def test_promoted_integer_contractions(tmp_path, name):
    """Check non-square shapes, sign extension, nonunit gains and batch reduction."""
    from m2m import convert

    class Product(torch.nn.Module):
        def forward(self, x, y, bias):
            x, y, bias = x.int(), y.int(), bias.int()
            if name == "mv":
                return torch.mv(x, y) + bias
            if name == "dot":
                return torch.dot(x, y) + bias
            if name == "addmv":
                return torch.addmv(bias, x, y, alpha=2, beta=-3)
            if name == "addbmm":
                return torch.addbmm(bias, x, y, alpha=-2, beta=3)
            if name == "linear":
                return torch.nn.functional.linear(x, y, bias)
            if name == "einsum":
                return torch.einsum("mk,kn->mn", x, y) + bias
            return torch.ops.aten._sparse_mm.default(x, y) + bias

    shapes = {
        "mv": [(4, 5), (5,), (4,)],
        "dot": [(5,), (5,), ()],
        "addmv": [(4, 5), (5,), (4,)],
        "addbmm": [(3, 4, 5), (3, 5, 2), (2,)],
        "linear": [(4, 5), (2, 5), (2,)],
    }.get(name, [(4, 5), (5, 2), (4, 2)])
    palette = np.array([-128, 127, -5, 0, 1, 17, -13], dtype=np.int8)
    arrays = [np.resize(palette, shape) for shape in shapes]
    model = Product()
    args = tuple(map(torch.from_numpy, arrays))
    expected = model(*args).numpy()
    converted = convert(model, args)
    assert not converted.opaque_calls
    module = converted.module
    module.verify()
    products = [op for op in module.walk() if op.name == "linalg.generic"
                and any(n.name == "arith.muli" for n in op.body.block.ops)
                and any(t.data.value == "reduction" for t in op.iterator_types)]
    assert len(products) == 1
    assert [v.type.element_type for v in products[0].inputs] == [builtin.i8, builtin.i8]
    function = next(op for op in module.ops if op.name == "func.func")
    function.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    actual = np.empty_like(expected, order="C")
    _execute(tmp_path, module, [*arrays, actual])
    np.testing.assert_array_equal(actual, expected)


def test_transpose_cannot_hide_intervening_arithmetic():
    from m2m import convert

    class Wide(torch.nn.Module):
        def forward(self, x, y):
            return x.int() @ (y.int() + 1024).T

    args = (torch.ones(2, 3, dtype=torch.int8), torch.ones(5, 3, dtype=torch.int8))
    module = convert(Wide(), args).module
    module.verify()
    product, = [op for op in module.walk() if op.name == "linalg.generic"
                and any(n.name == "arith.muli" for n in op.body.block.ops)]
    assert product.inputs[1].type.element_type == builtin.i32


@pytest.mark.parametrize("op", [torch.ops.aten.mv.default, torch.ops.aten.dot.default])
def test_vector_float_decomposition_preserves_framework_choice(op):
    from m2m.export import _integer_vector_product

    original = dict(torch.export.default_decompositions())[op]
    x = torch.tensor([1e8, 1.0, -1e8], dtype=torch.float32)
    left = x.unsqueeze(0) if op is torch.ops.aten.mv.default else x
    right = torch.ones_like(x)
    actual = _integer_vector_product(original)(left, right)
    torch.testing.assert_close(actual, original(left, right), rtol=0, atol=0)
