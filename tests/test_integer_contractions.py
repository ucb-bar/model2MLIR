"""Integer rewrites of quantized contractions against exact PyTorch arithmetic on the same codes."""

import pytest
import torch
import torch.nn.functional as F
import torch.ao.quantization.fx._decomposed  # noqa: F401 -- registers portable PT2E ops
from torch import nn
from torch.ao.quantization import allow_exported_model_train_eval

import m2m
from m2m.quantize.integer_reference import run_pt2e_integer_reference
from m2m.quantize.integerize import integerize_pt2e
from tests.test_activation_boundary_semantics import native_activation

A = torch.ops.aten
Q = torch.ops.quantized_decomposed
I8, U8 = (-128, 127, torch.int8), (0, 255, torch.uint8)
X_SCALE = 0.03


def codes(*shape, seed=0, dtype=torch.int8):
    low = -128 if dtype == torch.int8 else 0
    return torch.randint(low, low + 256, shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


class Site(nn.Module):
    """``contract`` of an activation and a stored weight with one scale per output channel."""

    def __init__(self, contract, weight, channels, axis=0, activation=(0, *I8), zeros=None):
        super().__init__()
        self.contract, self.axis, self.activation = contract, axis, activation
        self.bounds = I8 if weight.dtype == torch.int8 else U8
        self.register_buffer("weight", weight)
        self.register_buffer("scales", torch.linspace(0.004, 0.02, channels))
        self.register_buffer("zeros", torch.zeros(channels, dtype=torch.int64) if zeros is None else zeros)
        self.register_buffer("bias", torch.linspace(-3, 5, channels))

    def forward(self, x):
        if x.is_floating_point():
            x = Q.quantize_per_tensor(x, X_SCALE, *self.activation)
        return self.contract(Q.dequantize_per_tensor(x, X_SCALE, *self.activation), Q.dequantize_per_channel(
            self.weight, self.scales, self.zeros, self.axis, *self.bounds), self.bias)


def check(site, x, exact):
    """The rewrite and the reference equal ``exact`` in every bit, and the rewrite imports."""
    graph = torch.export.export(site, (x,)).module()
    reference = run_pt2e_integer_reference(graph, (x,), expected_contractions=1).output
    torch.testing.assert_close(reference, graph(x), atol=1e-3, rtol=1e-5)
    integer, receipt = integerize_pt2e(graph, (x,))
    assert receipt["refusals"] == [] and receipt["remaining_dequant_count"] == 0
    torch.testing.assert_close(reference, exact, atol=0, rtol=0)
    torch.testing.assert_close(integer(x), exact, atol=0, rtol=0)
    allow_exported_model_train_eval(integer)
    assert not m2m.convert(integer, (x,)).opaque_calls
    return receipt


# No two extents are equal, and each group has more than one input channel except in the depthwise case.
CONVOLUTIONS = {
    "1d": (F.conv1d, (2, 6, 17), (4, 6, 3), dict(stride=2, padding=1, dilation=2)),
    "1d_grouped": (F.conv1d, (2, 6, 17), (9, 2, 5), dict(stride=2, padding=3, groups=3)),
    "1d_unbatched": (F.conv1d, (6, 17), (9, 2, 5), dict(padding=1, groups=3)),
    "2d": (F.conv2d, (2, 5, 11, 8), (7, 5, 3, 4), dict(stride=(1, 2), padding=(2, 1))),
    "2d_unbatched_ungrouped": (F.conv2d, (5, 11, 8), (7, 5, 3, 4), dict(stride=(2, 1), padding=(0, 2))),
    "2d_grouped": (F.conv2d, (2, 6, 11, 8), (9, 2, 3, 4), dict(stride=(2, 1), padding=(0, 2), dilation=(1, 2), groups=3)),
    "2d_depthwise": (F.conv2d, (2, 5, 11, 8), (10, 1, 3, 4), dict(stride=(1, 2), padding=(2, 1), groups=5)),
    "2d_pointwise_grouped": (F.conv2d, (1, 6, 5, 7), (8, 3, 1, 1), dict(groups=2)),
    "2d_unbatched": (F.conv2d, (6, 11, 8), (4, 3, 3, 2), dict(groups=2)),
    "3d": (F.conv3d, (1, 3, 5, 8, 7), (4, 3, 2, 3, 1), dict(stride=(1, 2, 3), padding=(1, 0, 2))),
    "3d_grouped": (F.conv3d, (2, 4, 5, 8, 7), (6, 2, 2, 3, 4), dict(padding=(1, 0, 2), dilation=(2, 1, 1), groups=2)),
    "any_rank": (lambda x, w, b, groups: A.convolution(x, w, b, [2, 1], [1, 0], [1, 2], False, [0, 0], groups),
                 (2, 6, 11, 8), (9, 2, 3, 4), dict(groups=3)),
}


@pytest.mark.parametrize("name", CONVOLUTIONS)
def test_a_convolution_of_any_rank_and_groups_is_exact(name):
    convolve, x_shape, w_shape, options = CONVOLUTIONS[name]
    x, channels = codes(*x_shape), w_shape[0]
    site = Site(lambda x, w, b: convolve(x, w, b, **options), codes(*w_shape, seed=1), channels)
    spatial = [1] * (len(w_shape) - 2)
    exact = convolve(x.double(), site.weight.double(), None, **options).float() * torch.tensor(X_SCALE)
    exact = exact * site.scales.reshape(-1, *spatial) + site.bias.reshape(-1, *spatial)
    receipt = check(site, x, exact)
    whole = name in ("2d", "2d_unbatched_ungrouped")
    assert receipt["integer_conv_emitted"] == whole
    assert receipt["integer_mm_emitted"] == (0 if whole else options.get("groups", 1))


@pytest.mark.parametrize("name", ["1d_grouped", "2d_grouped", "2d_depthwise", "3d_grouped"])
def test_a_compiled_grouped_convolution_equals_the_rewrite(tmp_path, name):
    convolve, x_shape, w_shape, options = CONVOLUTIONS[name]
    split = torch.Size(x_shape).numel()

    def forward(values):  # the activation and the weight share the one argument of the native harness
        x, w = values[:split].reshape(x_shape), values[split:].reshape(w_shape)
        return convolve(Q.dequantize_per_tensor(x, X_SCALE, 0, *I8), Q.dequantize_per_tensor(w, 0.01, 0, *I8), **options)

    class Convolution(nn.Module):
        def forward(self, values):
            return forward(values)

    values = codes(split + torch.Size(w_shape).numel())
    integer, receipt = integerize_pt2e(torch.export.export(Convolution(), (values,)).module(), (values,))
    assert receipt["refusals"] == []
    allow_exported_model_train_eval(integer)
    compiled = native_activation(tmp_path, integer, values.numpy(), "-O2")
    torch.testing.assert_close(torch.from_numpy(compiled), integer(values), atol=0, rtol=0)


@pytest.mark.parametrize("bias_shape", [(7,), (5, 1), (5, 7)], ids=str)
@pytest.mark.parametrize("factors", [{}, {"alpha": -0.5, "beta": 2}, {"alpha": 3, "beta": 0}], ids=str)
def test_addmm_is_exact(factors, bias_shape):
    x, channels = codes(5, 11), 7
    site = Site(lambda x, w, b: torch.addmm(b, x, w, **factors), codes(11, 7, seed=1), channels, axis=1)
    site.bias = torch.linspace(-3, 5, torch.Size(bias_shape).numel()).reshape(bias_shape)
    exact = (x.double() @ site.weight.double()).float() * torch.tensor(X_SCALE) * site.scales
    exact = exact * factors.get("alpha", 1)
    check(site, x, exact + site.bias * factors.get("beta", 1) if factors.get("beta", 1) else exact)


@pytest.mark.parametrize("x_shape", [(2, 5, 11), (1, 6, 11), (2, 3, 5, 11)], ids=str)
def test_a_matmul_with_one_matrix_for_every_batch_is_exact(x_shape):
    x = codes(*x_shape)
    site = Site(lambda x, w, b: x @ w, codes(11, 7, seed=1), 7, axis=1)
    receipt = check(site, x, (x.double() @ site.weight.double()).float() * torch.tensor(X_SCALE) * site.scales)
    assert receipt["integer_mm_emitted"] == 1


CONTRACTIONS = {
    "linear": (F.linear, (3, 5, 11), (7, 11), 0, [-1]),
    "matmul": (lambda x, w, b: x @ w, (3, 5, 11), (3, 11, 7), 2, [-1]),
    "shared_matmul": (lambda x, w, b: x @ w, (3, 5, 11), (11, 7), 1, [-1]),
    "conv2d": (lambda x, w, b: F.conv2d(x, w, b, (2, 1), (1, 3), (1, 2)), (2, 6, 11, 8), (4, 6, 3, 2), 0, [-1, 1, 1]),
    "conv1d_grouped": (lambda x, w, b: F.conv1d(x, w, b, 2, 3, groups=3), (2, 6, 17), (9, 2, 5), 0, [-1, 1]),
}


@pytest.mark.parametrize("weight_dtype, first_zero, step", [(torch.int8, 0, 0), (torch.int8, -90, 7), (torch.uint8, 131, 5)])
@pytest.mark.parametrize("activation", [(0, *I8), (9, *I8), (-128, *I8), (128, *U8), (3, *U8)], ids=str)
@pytest.mark.parametrize("quantized_here", [False, True])
@pytest.mark.parametrize("name", CONTRACTIONS)
def test_zero_points_and_unsigned_codes_are_exact(name, quantized_here, activation, weight_dtype, first_zero, step):
    contract, x_shape, w_shape, axis, along = CONTRACTIONS[name]
    channels = w_shape[axis]
    x = codes(*x_shape, dtype=activation[-1])
    zeros = first_zero + step * torch.arange(channels)
    site = Site(contract, codes(*w_shape, seed=1, dtype=weight_dtype), channels, axis, activation, zeros)
    centered = site.weight.double() - zeros.reshape(-1, *[1] * (len(w_shape) - axis - 1))
    exact = contract(x.double() - activation[0], centered, None).float() * torch.tensor(X_SCALE)
    exact = exact * site.scales.reshape(along)
    if "matmul" not in name:
        exact = exact + site.bias.reshape(along)
    check(site, (x.float() - activation[0]) * X_SCALE if quantized_here else x, exact)


@pytest.mark.parametrize("dtype, zero, weight_zero", [(torch.int8, 9, -4), (torch.uint8, 128, 0), (torch.uint8, 7, 90)])
def test_a_compiled_product_with_zero_points_equals_the_rewrite(tmp_path, dtype, zero, weight_zero):
    class Convolution(nn.Module):
        def forward(self, values):
            x, w = values[: 2 * 4 * 17].reshape(2, 4, 17), values[2 * 4 * 17 :].reshape(6, 2, 5)
            bounds = I8 if dtype == torch.int8 else U8
            return F.conv1d(Q.dequantize_per_tensor(x, X_SCALE, zero, *bounds),
                            Q.dequantize_per_tensor(w, 0.01, weight_zero, *bounds), padding=2, groups=2)

    values = codes(2 * 4 * 17 + 6 * 2 * 5, dtype=dtype)
    integer, receipt = integerize_pt2e(torch.export.export(Convolution(), (values,)).module(), (values,))
    assert receipt["refusals"] == []
    allow_exported_model_train_eval(integer)
    compiled = native_activation(tmp_path, integer, values.numpy(), "-O2")
    torch.testing.assert_close(torch.from_numpy(compiled), integer(values), atol=0, rtol=0)


def test_every_integer_product_has_signed_operands():
    x = torch.randn(5, 11)
    site = Site(F.linear, codes(7, 11, seed=1, dtype=torch.uint8), 7, activation=(3, *U8), zeros=torch.full((7,), 90))
    integer, _ = integerize_pt2e(torch.export.export(site, (x,)).module(), (x,))
    allow_exported_model_train_eval(integer)
    module = m2m.convert(integer, (x,)).module
    assert "uint8" not in str(module)
    (product,) = [op for op in module.walk() if op.name == "linalg.generic"
                  and getattr(op.attributes.get("prov.op"), "data", None) == "int_matmul"]
    assert [op.name for op in product.body.block.ops][:2] == ["arith.extsi", "arith.extsi"]


def test_a_transposed_convolution_is_refused_by_name():
    site = Site(lambda x, w, b: A.convolution(x, w, None, [2, 2], [0, 0], [1, 1], True, [0, 0], 1),
                codes(6, 4, 3, 2), 6)
    x = codes(1, 6, 5, 7)
    _, receipt = integerize_pt2e(torch.export.export(site, (x,)).module(), (x,))
    assert "transposed convolution" in receipt["refusals"][0]["reason"]


def test_int8_capture_quantizes_addmm_with_a_stored_weight():
    pytest.importorskip("torchao")
    from m2m.capture import quantize_program
    from m2m.quantize import load_recipe
    from m2m.workload import Program

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(9, 11)
            self.weight, self.bias = nn.Parameter(torch.randn(11, 7)), nn.Parameter(torch.randn(7))

        def forward(self, x):
            return torch.addmm(self.bias, torch.relu(self.first(x)), self.weight)

    torch.manual_seed(0)
    model, x = Net().eval(), (torch.randn(5, 9),)
    integer, record, golden, _ = quantize_program(Program("net", model, x), load_recipe(None))
    assert record["annotated"]["contraction"] == record["integerized"] == 2
    assert F.cosine_similarity(torch.from_numpy(golden[0]).flatten(), model(*x).flatten(), 0) > 0.98
    assert not m2m.convert(integer, x).opaque_calls


class Embedding(nn.Module):
    """A decoder's output layer: hidden states times the transposed embedding table."""

    def __init__(self, table):
        super().__init__()
        self.first, self.table = nn.Linear(9, 11), nn.Parameter(torch.randn(table))

    def forward(self, x):
        return torch.relu(self.first(x)) @ self.table.transpose(-1, -2)


def test_int8_capture_quantizes_a_tied_embedding():
    pytest.importorskip("torchao")
    from m2m.capture import CaptureError, quantize_program
    from m2m.quantize import load_recipe
    from m2m.workload import Program

    torch.manual_seed(0)
    model, x = Embedding((20, 11)).eval(), (torch.randn(1, 5, 9),)
    integer, record, golden, _ = quantize_program(Program("tied", model, x), load_recipe(None))
    assert record["annotated"]["contraction"] == record["integerized"] == record["integer_contractions"] == 2
    assert F.cosine_similarity(torch.from_numpy(golden[0]).flatten(), model(*x).flatten(), 0) > 0.98
    assert not m2m.convert(integer, x).opaque_calls
    with pytest.raises(CaptureError, match="batched: .*geometry"):  # a broadcast that is not one matrix
        quantize_program(Program("batched", Embedding((3, 20, 11)).eval(), x), load_recipe(None))


class Layers(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


@pytest.mark.parametrize("recipe", ["default", "epilogue"])
@pytest.mark.parametrize("layers, shape", [
    ((nn.Conv1d, (6, 8, 3), dict(groups=2)), (2, 6, 9)),
    ((nn.Conv2d, (6, 12, (3, 2)), dict(groups=6, padding=1)), (2, 6, 9, 8)),
    ((nn.Conv3d, (4, 6, (2, 3, 1)), dict(groups=2)), (2, 4, 5, 7, 6)),
], ids=["1d", "2d", "3d"])
def test_int8_capture_quantizes_convolutions_of_every_rank(recipe, layers, shape):
    pytest.importorskip("torchao")
    from m2m.capture import quantize_program
    from m2m.quantize import load_recipe
    from m2m.workload import Program
    from tests.test_recipe_extensions import protocol

    kind, sizes, options = layers
    torch.manual_seed(0)
    model = Layers(kind(*sizes, **options), nn.ReLU(), kind(sizes[1], 5, 1)).eval()
    x = (torch.randn(shape),)
    integer, record, golden, _ = quantize_program(
        Program("net", model, x), load_recipe(None) if recipe == "default" else protocol("resnet50", software_admission=None))
    assert record["annotated"]["contraction"] == record["integerized"] == 2
    assert record["integer_reference"]["status"] == "match"
    if recipe == "epilogue":
        assert not record["epilogue"]["kept"]
    portable = model(*x)
    assert F.cosine_similarity(torch.from_numpy(golden[0]).flatten(), portable.flatten(), 0) > 0.98
    assert not m2m.convert(integer, x).opaque_calls
