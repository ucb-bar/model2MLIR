"""Compare the qualified source BF16 matrix-vector product with compiled MLIR."""

import ctypes
import shutil
import subprocess

import pytest
import torch

from m2m import convert
from m2m.ir.cpu_reduction import has_avx512_bf16_matvec_profile
from m2m.ir.text import module_to_text


class Projection(torch.nn.Module):
    def forward(self, lhs, weight):
        return lhs @ weight.T


@pytest.mark.parametrize("width", [1024, 2048, 2560])
def test_avx512_bf16_matvec_preserves_source_accumulation(tmp_path, width):
    tools = [shutil.which(name) for name in ("mlir-opt", "mlir-translate", "clang")]
    if not all(tools):
        pytest.skip("requires the MLIR tools and Clang")
    opt, translate, clang = tools
    generator = torch.Generator().manual_seed(42)
    lhs = torch.randn(1, width, generator=generator).bfloat16()
    weight = torch.randn(4096, width, generator=generator).bfloat16()
    lhs[0, 1] = 2.0**-130
    weight[0, 0] = -2.0**-131
    weight[1].fill_(-0.0)
    weight[2, 0] = float("inf")
    weight[3, 0] = float("nan")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        if not has_avx512_bf16_matvec_profile(lhs, weight.T):
            pytest.skip("requires the qualified oneDNN AVX512 BF16 profile")
        model = Projection()
        expected = model(lhs, weight)
        imported = convert(model, (lhs, weight))
        assert not imported.opaque_calls
        assert sum(op.name == "math.fma" for op in imported.module.walk()) == 2
        source = tmp_path / "matvec.mlir"
        source.write_text(module_to_text(imported.module))
        lowered = tmp_path / "llvm.mlir"
        pipeline = (
            "builtin.module(func.func(linalg-generalize-named-ops),"
            "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
            "buffer-results-to-out-params{modify-public-functions hoist-static-allocs},"
            "buffer-deallocation-pipeline,func.func(convert-linalg-to-loops,arith-expand{include-bf16}),"
            "convert-scf-to-cf,expand-strided-metadata,lower-affine,convert-math-to-llvm,"
            "finalize-memref-to-llvm,convert-arith-to-llvm,convert-index-to-llvm,convert-cf-to-llvm,"
            "convert-func-to-llvm{use-bare-ptr-memref-call-conv},reconcile-unrealized-casts)"
        )
        subprocess.run([opt, source, f"--pass-pipeline={pipeline}", "-o", lowered],
                       check=True, capture_output=True, timeout=30)
        ir = tmp_path / "matvec.ll"
        subprocess.run([translate, "--mlir-to-llvmir", lowered, "-o", ir],
                       check=True, capture_output=True, timeout=30)
        binary = tmp_path / "matvec.so"
        subprocess.run([clang, "-O2", "-shared", "-fPIC", ir, "-lm", "-o", binary],
                       check=True, capture_output=True, timeout=30)
        execute = ctypes.CDLL(str(binary)).forward
        execute.argtypes = (ctypes.c_void_p,) * 3
        execute.restype = None
        actual = torch.empty_like(expected)
        execute(lhs.data_ptr(), weight.data_ptr(), actual.data_ptr())
        nan = expected.isnan()
        assert torch.equal(actual.isnan(), nan)
        assert torch.equal(actual.view(torch.int16)[~nan], expected.view(torch.int16)[~nan])
    finally:
        torch.set_num_threads(previous)
