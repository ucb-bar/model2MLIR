"""Atlas patch Conv2d source view: exact receptive fields, separate FP8 policy."""

import pytest
import torch
from torch import nn

from m2m.capture.atlas_native_e8m0 import (
    AtlasNativeE8M0PatchConv, native_patch_conv_view, patch_scale_codes, patchify,
)
from m2m.capture.atlas_torchao import atlas_fp8pack_tensor


def _decoded(values, code):
    return atlas_fp8pack_tensor(values, code).float() * (2.0 ** (code - 127))


def test_patchify_is_the_exact_conv_receptive_field():
    torch.manual_seed(3)
    conv = nn.Conv2d(3, 5, kernel_size=4, stride=4).eval()
    with torch.no_grad():
        conv.weight.copy_(torch.randint(-8, 8, conv.weight.shape).float())
        conv.bias.copy_(torch.randint(-8, 8, conv.bias.shape).float())
    x = torch.randint(-8, 8, (2, 3, 8, 12)).float()
    patches = patchify(x, (4, 4))
    assert patches.shape == (2, 6, 48)
    # Small integers make every partial sum exact, so any receptive-field or
    # feature-order error shows up independent of reduction order.
    expected = nn.functional.conv2d(x.double(), conv.weight.double(), conv.bias.double(), stride=4)
    linear = patches.double() @ conv.weight.double().reshape(5, -1).T + conv.bias.double()
    assert torch.equal(expected, linear.reshape(2, 2, 3, 5).permute(0, 3, 1, 2))


@pytest.mark.parametrize("split_bias", [False, True])
def test_patch_view_matches_decoded_fp8_reference_and_exports_native_ops(split_bias):
    torch.manual_seed(5)
    model = nn.Sequential(nn.Conv2d(3, 6, kernel_size=2, stride=2)).eval()
    x = torch.randn(1, 3, 4, 6)
    codes = patch_scale_codes(model[0], patchify(x, (2, 2)))
    weight = model[0].weight.detach().clone()
    bias = model[0].bias.detach().clone()
    receipt = native_patch_conv_view(model, {"0": codes}, split_bias=split_bias)
    assert isinstance(model[0], AtlasNativeE8M0PatchConv)
    assert receipt["0"]["kind"] == "patch_conv2d_as_linear"
    assert receipt["0"]["bias_route"] == ("separate_f32_add" if split_bias else "native_qlinear_bias")
    packed = atlas_fp8pack_tensor(weight.reshape(6, -1), codes[1]).view(torch.uint8)
    assert torch.equal(model[0].weight_codes, packed)
    reference = (_decoded(patchify(x, (2, 2)).to(torch.bfloat16).float(), codes[0])
                 @ _decoded(weight.reshape(6, -1), codes[1]).T + bias)
    actual = model(x)
    assert actual.shape == (1, 6, 2, 3)
    assert torch.allclose(actual, reference.reshape(1, 2, 3, 6).permute(0, 3, 1, 2), rtol=0, atol=1e-6)
    exported = torch.export.export(model, (x,))
    targets = [str(node.target) for node in exported.graph.nodes if node.op == "call_function"]
    assert targets.count("atlas.quantize_act.default") == 1
    assert targets.count("atlas.qlinear.default") == 1
    assert "aten.convolution.default" not in targets
    assert ("aten.add.Tensor" in targets) == split_bias


@pytest.mark.parametrize("conv", [
    nn.Conv2d(3, 4, kernel_size=3, stride=1),
    nn.Conv2d(3, 4, kernel_size=2, stride=2, padding=1),
    nn.Conv2d(4, 4, kernel_size=2, stride=2, groups=2),
    nn.Conv2d(3, 4, kernel_size=2, stride=2, dilation=2),
])
def test_patch_view_refuses_overlapping_padded_grouped_or_dilated_conv(conv):
    with pytest.raises(ValueError, match="admits only"):
        native_patch_conv_view(nn.Sequential(conv), {"0": (121, 117)})


def test_patch_view_refuses_bad_codes_and_indivisible_extent():
    model = nn.Sequential(nn.Conv2d(3, 4, kernel_size=2, stride=2)).eval()
    with pytest.raises(ValueError, match="scale pair"):
        native_patch_conv_view(model, {"0": (121, 200)})
    native_patch_conv_view(model, {"0": (121, 127)})
    with pytest.raises(ValueError, match="divisible"):
        model(torch.randn(1, 3, 5, 4))


def test_patch_scale_codes_cover_bf16_operands():
    conv = nn.Conv2d(1, 1, kernel_size=1, stride=1)
    with torch.no_grad():
        conv.weight.fill_(0.875)
    assert patch_scale_codes(conv, torch.full((1, 1, 1, 1), 448.0)) == (127, 118)
    with pytest.raises(ValueError, match="nonfinite"):
        patch_scale_codes(conv, torch.full((1, 1, 1, 1), float("inf")))
