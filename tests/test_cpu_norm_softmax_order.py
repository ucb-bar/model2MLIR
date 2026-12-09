"""Compile the qualified PyTorch DEFAULT x86 LayerNorm and softmax orders and compare them bit for bit."""

import ctypes
import shutil
import subprocess

import pytest
import torch

from m2m import convert
from m2m.ir.cpu_reduction import has_default_x86_layer_norm_profile, has_default_x86_softmax_profile
from m2m.ir.text import module_to_text

PIPELINE = (
    "builtin.module(func.func(linalg-generalize-named-ops),"
    "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
    "buffer-results-to-out-params{modify-public-functions hoist-static-allocs},"
    "buffer-deallocation-pipeline,func.func(convert-linalg-to-loops,arith-expand{include-bf16}),"
    "convert-scf-to-cf,expand-strided-metadata,lower-affine,convert-math-to-llvm,convert-math-to-libm,"
    "finalize-memref-to-llvm,convert-arith-to-llvm,convert-index-to-llvm,convert-cf-to-llvm,"
    "convert-func-to-llvm{use-bare-ptr-memref-call-conv},reconcile-unrealized-casts)"
)


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _compile(tmp_path, module):
    tools = [shutil.which(name) for name in ("mlir-opt", "mlir-translate", "clang")]
    if not all(tools):
        pytest.skip("requires the MLIR tools and Clang")
    opt, translate, clang = tools
    source, lowered, ir, binary = (tmp_path / name for name in ("m.mlir", "llvm.mlir", "m.ll", "m.so"))
    source.write_text(module_to_text(module))
    subprocess.run([opt, source, f"--pass-pipeline={PIPELINE}", "-o", lowered], check=True, capture_output=True,
                   timeout=120)
    subprocess.run([translate, "--mlir-to-llvmir", lowered, "-o", ir], check=True, capture_output=True, timeout=60)
    # Baseline x86-64 has no FMA, as in the DEFAULT kernels; every multiply and add rounds.
    subprocess.run([clang, "-O2", "-ffp-contract=off", "-shared", "-fPIC", ir, "-lm", "-o", binary], check=True,
                   capture_output=True, timeout=120)
    return ctypes.CDLL(str(binary)).forward


def _bf16(shape, generator, scale, offset):
    values = torch.randn(shape, generator=generator) * scale + offset
    return values.bfloat16()


class LayerNorm(torch.nn.Module):
    def __init__(self, width, affine):
        super().__init__()
        self.width, self.affine = width, affine

    def forward(self, x, *params):
        weight, bias = params if self.affine else (None, None)
        return torch.nn.functional.layer_norm(x, (self.width,), weight, bias, 1e-6)


# 768: three chunks (SigLIP); 20: one vector and a serial tail; 1000: four chunks and a tail;
# 4352: seventeen chunks, a five-level cascade.
@pytest.mark.parametrize("width", [768, 20, 1000, 4352])
@pytest.mark.parametrize("affine", [None, torch.bfloat16, torch.float32])
def test_bf16_layer_norm_matches_default_x86_kernel(tmp_path, one_thread, width, affine):
    generator = torch.Generator().manual_seed(width)
    x = _bf16((5, width), generator, 3.0, 20.0)
    x[1] = _bf16((width,), generator, 1e-3, 0.0)
    x[2, :width // 2] = -0.0
    x[3] = x[3, 0]  # constant row: zero variance
    params = () if affine is None else (torch.randn(width, generator=generator).to(affine),
                                        torch.randn(width, generator=generator).to(affine))
    if not has_default_x86_layer_norm_profile(x, *(params or (None, None))):
        pytest.skip("requires the qualified PyTorch DEFAULT x86 profile")
    model = LayerNorm(width, affine is not None)
    expected = model(x, *params)
    imported = convert(model, (x, *params))
    assert not imported.opaque_calls
    assert not any(op.name == "linalg.reduce" for op in imported.module.walk())
    forward = _compile(tmp_path, imported.module)
    forward.argtypes = (ctypes.c_void_p,) * (2 + len(params))
    forward.restype = None
    actual = torch.empty_like(expected)
    forward(x.data_ptr(), *(p.data_ptr() for p in params), actual.data_ptr())
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


class Softmax(torch.nn.Module):
    def forward(self, x):
        return torch.softmax(x, -1)


# 1024: the SigLIP attention rows; 163: blocks and a tail; 7: below one vector.
@pytest.mark.parametrize("width", [1024, 163, 7])
def test_fp32_softmax_matches_default_x86_kernel(tmp_path, one_thread, width):
    generator = torch.Generator().manual_seed(width)
    x = torch.randn((6, width), generator=generator) * 4
    x[1] = torch.randn(width, generator=generator) * 40
    x[2, ::3] = -3.3895313892515355e+38  # masked keys
    x[3] = 0.0
    if not has_default_x86_softmax_profile(x):
        pytest.skip("requires the qualified PyTorch DEFAULT x86 profile")
    model = Softmax()
    expected = model(x)
    imported = convert(model, (x,))
    assert not imported.opaque_calls
    assert any(op.name == "scf.for" for op in imported.module.walk()) == (width >= 16)
    forward = _compile(tmp_path, imported.module)
    forward.argtypes = (ctypes.c_void_p,) * 2
    forward.restype = None
    actual = torch.empty_like(expected)
    forward(x.data_ptr(), actual.data_ptr())
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
