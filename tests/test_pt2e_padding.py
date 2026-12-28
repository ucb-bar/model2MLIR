"""Real PT2E capture must not silently skip the string-padding Conv2d overload."""

import m2m
import pytest
import torch
from m2m.quantize.integer_reference import run_pt2e_integer_reference
from m2m.quantize.integerize import integerize_pt2e
from m2m.quantize.padding import normalize_conv2d_padding
from tests.helpers import opaque_report, static_w8a8
from torch import nn
from torch._subclasses.fake_tensor import FakeTensor


class PaddedConv(nn.Module):
    def __init__(self, padding, kernel_size, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size, padding=padding, dilation=dilation)
        self.fc = nn.Linear(4, 2)

    def forward(self, image):
        return self.fc(self.conv(image).mean((2, 3)))


def test_string_padding_is_quantized_and_integerized():
    # Cover valid, symmetric same, asymmetric same, and dilated same. No model
    # names or target shapes are part of this generic capture regression.
    for padding, kernel, dilation in (("valid", 3, 1), ("same", 3, 1), ("same", 4, 1), ("same", 4, 2)):
        torch.manual_seed(7)
        model = PaddedConv(padding, kernel, dilation).eval()
        inputs = (torch.randn(1, 3, 9, 9),)
        quantized, stats = static_w8a8(model, inputs, weight_granularity="tensor")
        assert stats["annotated"] == {"contraction": 2, "operand_sum": 0, "window_mean": 0}
        assert stats["conv2d_padding_normalizations"] == 1
        reference = run_pt2e_integer_reference(quantized, inputs, expected_contractions=2)
        integer, receipt = integerize_pt2e(quantized, inputs)
        assert receipt["conv2d_integerized"] == 1 and receipt["linear_integerized"] == 1, receipt
        assert receipt["quantized_contractions_remaining"] == 0 and receipt["refusals"] == []
        torch.testing.assert_close(integer(*inputs), reference.output, atol=0, rtol=0)
        result = m2m.convert(integer, inputs)
        assert opaque_report(result.mlir_text) == {}
        assert 'prov.aten = "aten._int_mm.default"' in result.mlir_text


def test_padding_normalization_preserves_float_values_and_keyword_arguments():
    for padding, kernel, dilation in (("valid", 3, 1), ("same", 3, 1), ("same", (4, 3), 1), ("same", 4, 2)):
        torch.manual_seed(11)
        inputs = (torch.randn(1, 3, 9, 9),)
        exported = torch.export.export(PaddedConv(padding, kernel, dilation).eval(), inputs).module()
        expected = exported(*inputs)
        conv = next(node for node in exported.graph.nodes if node.target == torch.ops.aten.conv2d.padding)
        # Exercise the same schema binding with kwargs rather than the common
        # exporter's positional form; defaults must not overwrite supplied pads.
        arguments = list(torch.ops.aten.conv2d.padding._schema.arguments)
        conv.kwargs = {argument.name: value for argument, value in zip(arguments[2:], conv.args[2:])}
        conv.args = conv.args[:2]
        receipt = normalize_conv2d_padding(exported)
        assert len(receipt) == 1 and receipt[0]["padding"] == padding
        torch.testing.assert_close(exported(*inputs), expected, atol=0, rtol=0)


def test_asymmetric_padding_has_exact_fake_tensor_metadata_and_source_ancestry():
    inputs = (torch.randn(1, 3, 9, 9),)
    exported = torch.export.export(PaddedConv("same", (4, 3)).eval(), inputs).module()
    conv = next(node for node in exported.graph.nodes if node.target == torch.ops.aten.conv2d.padding)
    source_input = conv.args[0].meta["val"]
    conv.meta["custom"] = {"m2m_lineage": ["source-conv"]}

    receipt = normalize_conv2d_padding(exported)
    padded = next(node for node in exported.graph.nodes if node.target == torch.ops.aten.constant_pad_nd.default)
    value = padded.meta["val"]
    assert isinstance(value, FakeTensor)
    assert value.fake_mode is source_input.fake_mode
    assert value.shape == (1, 3, 12, 11)
    assert value.dtype == source_input.dtype and value.device == source_input.device
    assert padded.meta["custom"] == {
        "m2m_lineage": ["source-conv"],
        "m2m_transform": "conv2d_string_padding",
    }
    assert "_m2m_node_id" not in padded.meta
    assert receipt[0]["source_ids"] == ["source-conv"]


def test_asymmetric_padding_refuses_missing_input_fake_tensor_metadata():
    inputs = (torch.randn(1, 3, 9, 9),)
    exported = torch.export.export(PaddedConv("same", (4, 3)).eval(), inputs).module()
    conv = next(node for node in exported.graph.nodes if node.target == torch.ops.aten.conv2d.padding)
    conv.args[0].meta.pop("val")
    with pytest.raises(ValueError, match="FakeTensor"):
        normalize_conv2d_padding(exported)


def test_string_padding_conv_folds_batch_norm_and_integerizes():
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding="same"), nn.BatchNorm2d(4), nn.ReLU()).eval()
    inputs = (torch.randn(1, 3, 8, 8),)
    quantized, stats = static_w8a8(model, inputs)
    assert stats["annotated"] == {"contraction": 1, "operand_sum": 0, "window_mean": 0} and stats["conv2d_padding_normalizations"] == 1
    assert not any("batch_norm" in str(node.target) for node in quantized.graph.nodes)
    integer, receipt = integerize_pt2e(quantized, inputs)
    assert receipt["conv2d_integerized"] == 1 and receipt["refusals"] == []
    result = m2m.convert(integer, inputs)
    assert not result.opaque_calls
    assert 'prov.conv_path = "direct_contraction"' in result.mlir_text
