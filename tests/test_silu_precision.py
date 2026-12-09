"""Half sigmoid and SiLU use f32 opmath before one narrowing."""

import ctypes
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from m2m.ir.decompositions import _cast_tensor, decompose_sigmoid, decompose_silu
from m2m.ir.text import module_to_text

CASES = [
    (torch.bfloat16, builtin.bf16),
    (torch.float16, builtin.f16),
    (torch.float32, builtin.f32),
]


def _input(dtype):
    generator = torch.Generator().manual_seed(192)
    x = torch.randn((2, 4096), generator=generator) * 7
    x[0, :13] = torch.tensor(
        [
            -100.0,
            -90.0,
            -30.0,
            -10.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            10.0,
            30.0,
            90.0,
            100.0,
            1e-7,
        ]
    )
    # Reciprocal multiplication hits the FP16 rounding midpoint here; direct
    # framework division rounds to the adjacent value instead.
    x[0, 13] = -2.724609375
    return x.to(dtype)


def _module(dtype, elem, decompose, native=False):
    x = _input(dtype)
    typ = builtin.TensorType(builtin.f32 if native else elem, x.shape)
    block = Block(arg_types=[typ])
    value = block.args[0]
    if native and elem != builtin.f32:
        ops, value = _cast_tensor(value, list(x.shape), elem)
        block.add_ops(ops)
    result = decompose([value], {"val": torch.empty_like(x)}, decompose.__name__)
    block.add_ops(result.ops)
    value = result.result
    if native and elem != builtin.f32:
        ops, value = _cast_tensor(value, list(x.shape), builtin.f32)
        block.add_ops(ops)
    block.add_op(func.ReturnOp(value))
    fn = func.FuncOp("forward", ([typ], [value.type]), Region(block))
    fn.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    module = builtin.ModuleOp([fn])
    module.verify()
    return module, x


ACTIVATION_CASES = [
    (dtype, elem, decompose, activation)
    for dtype, elem in CASES
    for decompose, activation in [
        (decompose_silu, torch.nn.functional.silu),
        (decompose_sigmoid, torch.sigmoid),
    ]
    if dtype != torch.float32 or decompose is decompose_silu
]


@pytest.mark.parametrize("dtype,elem,decompose,activation", ACTIVATION_CASES)
def test_activation_preserves_output_dtype_and_wide_intermediates(dtype, elem, decompose, activation):
    module, _ = _module(dtype, elem, decompose)
    for op in module.walk():
        if op.name in {
            "arith.addf",
            "arith.mulf",
            "arith.divf",
            "math.exp",
            "arith.negf",
        }:
            assert op.results[0].type == builtin.f32
    assert sum(op.name == "arith.truncf" for op in module.walk()) == int(
        elem != builtin.f32
    )
    assert module.body.block.first_op.function_type.outputs.data[0].element_type == elem


@pytest.mark.parametrize("dtype,elem,decompose,activation", ACTIVATION_CASES)
def test_exported_activation_retains_opmath(dtype, elem, decompose, activation):
    import m2m

    class Model(torch.nn.Module):
        def forward(self, x):
            return activation(x)

    result = m2m.convert(
        Model(), (_input(dtype),)
    )
    exp = [op for op in result.module.walk() if op.name == "math.exp"]
    assert len(exp) == 1 and exp[0].results[0].type == builtin.f32
    assert sum(op.name == "arith.truncf" for op in result.module.walk()) == int(
        elem != builtin.f32
    )


def _descriptor(a):
    class Descriptor(ctypes.Structure):
        _fields_ = [
            ("allocated", ctypes.c_void_p),
            ("aligned", ctypes.c_void_p),
            ("offset", ctypes.c_int64),
            ("sizes", ctypes.c_int64 * 2),
            ("strides", ctypes.c_int64 * 2),
        ]

    return Descriptor(
        a.ctypes.data,
        a.ctypes.data,
        0,
        (ctypes.c_int64 * 2)(*a.shape),
        (ctypes.c_int64 * 2)(*(s // a.itemsize for s in a.strides)),
    )


def _native_tools():
    translate = os.environ.get("MERLIN_MLIR_TRANSLATE") or shutil.which(
        "mlir-translate"
    )
    llvm_bin = Path(translate).parent if translate else None
    tools = {"mlir-translate": translate, "cc": shutil.which("cc")}
    tools.update((name, str(llvm_bin / name) if llvm_bin else None) for name in ("mlir-opt", "opt", "llc"))
    for name, tool in tools.items():
        if not tool or not shutil.which(tool):
            pytest.fail(f"native activation tests require {name}")
    return tools


def test_native_activation_requires_llvm_without_translate_override(monkeypatch):
    monkeypatch.delenv("MERLIN_MLIR_TRANSLATE", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(pytest.fail.Exception, match="native activation tests require mlir-translate"):
        _native_tools()


@pytest.mark.parametrize("optimization", ["-O0", "-O2"])
@pytest.mark.parametrize("dtype,elem,decompose,activation", ACTIVATION_CASES)
def test_native_activation_matches_framework(tmp_path, dtype, elem, optimization, decompose, activation):
    tools = _native_tools()
    module, x = _module(dtype, elem, decompose, native=True)
    source, lowered, llvm = [
        tmp_path / n for n in ("model.mlir", "llvm.mlir", "model.ll")
    ]
    library = tmp_path / f"model_{dtype}_{optimization}.so"
    source.write_text(str(module))
    pipeline = "builtin.module(one-shot-bufferize{bufferize-function-boundaries},buffer-results-to-out-params{modify-public-functions},convert-linalg-to-loops,expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-math-to-libm,convert-arith-to-llvm,finalize-memref-to-llvm,convert-func-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)"
    subprocess.run(
        [tools["mlir-opt"], str(source), "--pass-pipeline=" + pipeline, "-o", str(lowered)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [tools["mlir-translate"], "--mlir-to-llvmir", str(lowered), "-o", str(llvm)],
        check=True,
        capture_output=True,
    )
    optimized, obj = tmp_path / "optimized.ll", tmp_path / "model.o"
    subprocess.run([tools["opt"], optimization, "-S", str(llvm), "-o", str(optimized)], check=True,
                   capture_output=True)
    subprocess.run([tools["llc"], optimization, "-relocation-model=pic", "-filetype=obj",
                    str(optimized), "-o", str(obj)], check=True, capture_output=True)
    subprocess.run([tools["cc"], "-shared", str(obj), "-lm", "-o", str(library)], check=True,
                   capture_output=True)
    entry = ctypes.CDLL(str(library))._mlir_ciface_forward
    entry.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    entry.restype = None
    arrays = [x.float().numpy(), np.full(x.shape, np.nan, dtype=np.float32)]
    descriptors = [_descriptor(a) for a in arrays]
    entry(*(ctypes.byref(d) for d in descriptors))
    expected = activation(x).float().numpy()
    if dtype == torch.float32:
        np.testing.assert_allclose(arrays[-1], expected, atol=1e-7, rtol=4e-7)
    else:
        np.testing.assert_array_equal(arrays[-1].view(np.uint32), expected.view(np.uint32))


# The DEFAULT kernels' vectorized exp is std::exp lane by lane, so the compiled IR linked
# against the same libm must reproduce every bit; AVX2/AVX512 kernels use SLEEF instead.
PIPELINE = (
    "builtin.module(func.func(linalg-generalize-named-ops),"
    "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
    "buffer-results-to-out-params{modify-public-functions hoist-static-allocs},"
    "buffer-deallocation-pipeline,func.func(convert-linalg-to-loops,arith-expand{include-bf16}),"
    "convert-scf-to-cf,expand-strided-metadata,lower-affine,convert-math-to-libm,"
    "finalize-memref-to-llvm,convert-arith-to-llvm,convert-index-to-llvm,convert-cf-to-llvm,"
    "convert-func-to-llvm{use-bare-ptr-memref-call-conv},reconcile-unrealized-casts)"
)


class SiLU(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.silu(x)


def _encodings(dtype):
    """Every BF16 and FP16 encoding; for FP32 every 997th of the 2**32 encodings
    (both signs, every binade, subnormals, infinities, NaNs) plus the extremes."""
    if dtype != torch.float32:
        return torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(dtype)
    stride = np.arange(0, 1 << 32, 997, dtype=np.uint64).astype(np.uint32)
    extremes = np.array([0, 1, 0x7FFFFF, 0x800000, 0x3F800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00000],
                        dtype=np.uint32)
    bits = np.concatenate([stride, extremes, extremes | np.uint32(0x80000000)])
    return torch.from_numpy(bits.view(np.float32).copy())


def _compile_forward(tmp_path, module):
    tools = [shutil.which(name) for name in ("mlir-opt", "mlir-translate", "clang")]
    if not all(tools):
        pytest.skip("requires the MLIR tools and Clang")
    opt, translate, clang = tools
    source, lowered, ir, binary = (tmp_path / n for n in ("m.mlir", "llvm.mlir", "m.ll", "m.so"))
    source.write_text(module_to_text(module))
    subprocess.run([opt, source, f"--pass-pipeline={PIPELINE}", "-o", lowered], check=True,
                   capture_output=True, timeout=120)
    subprocess.run([translate, "--mlir-to-llvmir", lowered, "-o", ir], check=True, capture_output=True,
                   timeout=60)
    # Baseline x86-64 without contraction, as the DEFAULT kernels are built; -lm is the libm Torch calls.
    subprocess.run([clang, "-O2", "-ffp-contract=off", "-shared", "-fPIC", ir, "-lm", "-o", binary],
                   check=True, capture_output=True, timeout=120)
    forward = ctypes.CDLL(str(binary)).forward
    forward.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    forward.restype = None
    return forward


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_exported_silu_divides_once_like_the_framework_kernel(tmp_path, dtype):
    """ATen's silu_kernel computes x / (1 + exp(-x)) with one division, never x * sigmoid(x)."""
    import m2m

    if torch.backends.cpu.get_cpu_capability() != "DEFAULT" or torch.get_num_threads() != 1:
        pytest.skip("requires the DEFAULT ATen kernels on one thread")
    x = _encodings(dtype)
    imported = m2m.convert(SiLU(), (x,))
    assert not imported.opaque_calls
    assert imported.aten_ops.get("aten.silu.default") == 1
    names = [op.name for op in imported.module.walk()]
    assert names.count("math.exp") == names.count("arith.divf") == 1
    assert "arith.mulf" not in names
    forward = _compile_forward(tmp_path, imported.module)
    expected = SiLU()(x)
    actual = torch.empty_like(expected)
    forward(x.data_ptr(), actual.data_ptr())
    nan = expected.isnan()
    assert torch.equal(actual.isnan(), nan)
    integer = {torch.float32: torch.int32}.get(dtype, torch.int16)
    assert torch.equal(actual[~nan].view(integer), expected[~nan].view(integer))
