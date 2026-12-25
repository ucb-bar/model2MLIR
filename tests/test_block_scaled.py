"""Block-scaled operands: PyTorch arithmetic, exported operators and the imported IR agree bit for bit."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from xdsl.dialects import builtin

from m2m.api import convert
from m2m.ir.block_scaled import SCALE, SCALE_MODES, block_decode, block_encode, matmul
from m2m.ir.float_storage import decode, encode
from m2m.ir.text import module_to_text

ELEMENTS = ["f4E2M1FN", "f6E2M3FN", "f6E3M2FN", "f8E4M3FN", "f8E5M2"]


def _values(*shape):
    """Normal values with block peaks spread over many powers of two, and signed zeros."""
    generator = torch.Generator().manual_seed(5)
    values = torch.randn(shape, generator=generator) * 2.0 ** torch.randint(-6, 7, (shape[0], 1), generator=generator)
    values[0, :4] = torch.tensor([0.0, -0.0, 1.0, -1.0])
    return values


@pytest.mark.parametrize("mode", ["default", *SCALE_MODES])
@pytest.mark.parametrize("element", ELEMENTS)
def test_encoding_matches_torchao(element, mode):
    config = pytest.importorskip("torchao.prototype.mx_formats").MXDynamicActivationMXWeightConfig()
    scaling = config.scaling_mode if mode == "default" else type(config.scaling_mode)(mode)
    mx = pytest.importorskip("torchao.prototype.mx_formats.mx_tensor")
    names = {"f4E2M1FN": torch.float4_e2m1fn_x2, "f6E2M3FN": "fp6_e2m3", "f6E3M2FN": "fp6_e3m2",
             "f8E4M3FN": torch.float8_e4m3fn, "f8E5M2": torch.float8_e5m2}
    values = _values(4, 96)
    values[1, :32], values[2, :32] = values[1, :32] / values[1, :32].abs().max() * 7, 448.0  # peaks at a limit
    scales, codes = mx.to_mx(values, names[element], 32, scaling)
    if element == "f4E2M1FN":  # TorchAO packs two codes per byte
        codes = pytest.importorskip("torchao.prototype.mx_formats.kernels").unpack_uint4(codes)
    ours, factors = block_encode(values, element, -1, 32, **({} if mode == "default" else {"mode": mode}))
    assert torch.equal(decode(factors, SCALE), decode(scales.view(torch.int8).reshape(factors.shape), SCALE))
    assert torch.equal(ours.view(torch.uint8), codes.view(torch.uint8).reshape(ours.shape))


@pytest.mark.parametrize("element", ELEMENTS)
def test_block_edges(element):
    values = torch.zeros(1, 72)
    values[0, 1], values[0, 32], values[0, 71] = -0.0, 2.0**-140, 2e38
    codes, scales = block_encode(values, element, -1, 32)
    assert scales.shape == (1, 3)  # 72 elements: the last block is padded with zeros
    decoded = block_decode(codes, scales, element, -1, 32)
    assert torch.equal(decoded[0, :32], torch.zeros(32)) and torch.signbit(decoded[0, 1])
    assert torch.isfinite(decoded).all()
    assert decoded[0, 71] == pytest.approx(2e38, rel=0.34)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="requires finite lanes"):
            block_encode(torch.full((1, 32), bad), element, -1, 32)


class Product(torch.nn.Module):
    def __init__(self, element, block, transpose_b):
        super().__init__()
        self.element, self.block, self.transpose_b = element, block, transpose_b

    def forward(self, a, b):
        if not self.block:
            return matmul(encode(a, self.element), encode(b, self.element), self.element, self.element, torch.bfloat16,
                          transpose_b=self.transpose_b)
        left, a_scales = block_encode(a, self.element, -1, self.block, mode="floor", max_exp=1)
        right, b_scales = block_encode(b, self.element, -1 if self.transpose_b else -2, self.block)
        return matmul(left, right, self.element, self.element, torch.bfloat16, a_scales, b_scales, self.block,
                      self.transpose_b)


# K = 40 needs padding to whole blocks of 32; a batch of three shares or repeats B.
@pytest.mark.parametrize(("a", "b", "transpose_b"), [
    ((6, 40), (40, 5), False), ((6, 64), (5, 64), True), ((3, 4, 40), (40, 5), False), ((3, 4, 32), (3, 32, 5), False)])
@pytest.mark.parametrize(("element", "block"), [("f8E4M3FN", 32), ("f4E2M1FN", 32), ("f8E4M3FN", 0)])
def test_imported_product_computes_what_pytorch_computes(tmp_path, element, block, a, b, transpose_b):
    inputs = (_values(*a[:-2], *a[-2:]) if len(a) == 2 else torch.stack([_values(*a[1:])] * a[0]) * 0.75,
              _values(*b) if len(b) == 2 else torch.stack([_values(*b[1:])] * b[0]))
    if not block:
        inputs = tuple(value.clamp(-8, 8) for value in inputs)
    model = Product(element, block, transpose_b)
    expected = model(*inputs)
    program = torch.export.export(model, inputs)
    assert torch.equal(program.module()(*inputs), expected)
    result = convert(program, inputs)
    assert not result.opaque_calls
    products = [op for op in result.module.walk()
                if op.name == "linalg.generic" and len(op.inputs) == (4 if block else 2)
                and {str(value.type.element_type) for value in op.inputs} <= {element, SCALE}]
    assert len(products) == 1
    assert torch.equal(_run(tmp_path, result, expected), expected)


class Packed(torch.nn.Module):
    """The codes and scales as bytes of one buffer, or the numbers they stand for."""

    def __init__(self, element, numbers):
        super().__init__()
        self.element, self.numbers = element, numbers

    def forward(self, a):
        codes, scales = block_encode(a, self.element, -1, 32)
        if self.numbers:
            return decode(codes, self.element) * decode(scales, SCALE)
        return torch.cat((codes, scales, codes & 15), -1)


@pytest.mark.parametrize("numbers", [False, True])
@pytest.mark.parametrize("element", ["f4E2M1FN", "f6E3M2FN", "f8E4M3FN"])
def test_other_operators_read_codes_as_the_bytes_of_pytorch(tmp_path, element, numbers):
    inputs, model = (_values(4, 32),), Packed(element, numbers)
    expected = model(*inputs)
    result = convert(torch.export.export(model, inputs), inputs)
    assert torch.equal(_run(tmp_path, result, expected), expected)


def _run(tmp_path, result, expected):
    """Compile the imported program for this host and run it on its recorded arguments."""
    tools = [shutil.which(name) for name in ("mlir-opt", "mlir-translate", "clang")]
    if not all(tools):
        pytest.skip("native execution needs mlir-opt, mlir-translate and clang")
    opt, translate, clang = tools
    lib = Path(opt).resolve().parent.parent / "lib"
    if not list(lib.glob("libmlir_apfloat_wrappers*")):
        pytest.skip("native execution of small floats needs libmlir_apfloat_wrappers")
    function = next(op for op in result.module.ops if op.name == "func.func" and op.body.blocks)
    function.attributes["llvm.emit_c_interface"] = builtin.UnitAttr()
    source, low, ll, so = (tmp_path / name for name in ("m.mlir", "l.mlir", "m.ll", "m.so"))
    source.write_text(module_to_text(result.module))
    # APFloat rounds each truncf once. arith-expand rounds f8 through f16 and loses signs of small f4 values.
    pipeline = ("builtin.module(one-shot-bufferize{bufferize-function-boundaries},"
                "buffer-results-to-out-params{modify-public-functions},convert-linalg-to-loops,"
                "convert-arith-to-apfloat,expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-math-to-libm,convert-arith-to-llvm,"
                "finalize-memref-to-llvm,convert-func-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)")
    for command in ([opt, source, f"--pass-pipeline={pipeline}", "-o", low],
                    [translate, "--mlir-to-llvmir", low, "-o", ll],
                    [clang, "-O1", "-fPIC", "-shared", ll, "-lm", f"-L{lib}", f"-Wl,-rpath,{lib}",
                     "-lmlir_c_runner_utils", "-lmlir_apfloat_wrappers", "-o", so]):
        subprocess.run(list(map(str, command)), check=True, capture_output=True, text=True)
    out = np.zeros(tuple(expected.shape), dtype={1: np.uint8, 2: np.uint16, 4: np.uint32}[expected.element_size()])
    entry = ctypes.CDLL(str(so))._mlir_ciface_forward
    entry.restype = None
    arrays = [argument.value.detach().contiguous().numpy().copy() for argument in result.arguments] + [out]
    entry(*(ctypes.byref(_descriptor(array)) for array in arrays))
    return torch.from_numpy(out).view(expected.dtype)


def _descriptor(array):
    class Descriptor(ctypes.Structure):
        _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                    ("sizes", ctypes.c_int64 * array.ndim), ("strides", ctypes.c_int64 * array.ndim)]

    return Descriptor(array.ctypes.data, array.ctypes.data, 0, array.ctypes.shape_as(ctypes.c_int64),
                      (ctypes.c_int64 * array.ndim)(*(stride // array.itemsize for stride in array.strides)))


def test_mismatched_operands_are_refused():
    codes, scales = block_encode(torch.ones(4, 32), "f8E4M3FN", -1, 32)

    class Bad(torch.nn.Module):
        def forward(self, a, s):
            return matmul(a, a, "f8E4M3FN", "f8E4M3FN", torch.float32, s, s, 16, True)

    with pytest.raises(Exception, match="one scale per 16 elements"):
        torch.export.export(Bad(), (codes, scales))
