"""Static mask rewrites preserve the exported source result."""

import unittest

import torch

from m2m.capture.constant_masks import reexport_static_mask_view


class _RoundTrip(torch.nn.Module):
    def __init__(self, *, all_true: bool):
        super().__init__()
        self.all_true = all_true

    def forward(self, source):
        values = source.reshape(1, -1)
        mask = torch.ones((1, 2, 2), dtype=torch.bool).reshape(1, -1)
        if not self.all_true:
            mask = mask & (values > 0)
        selected = values[mask]
        destination = torch.zeros_like(values)
        destination.index_put_([mask], selected)
        return destination


class ConstantMaskTests(unittest.TestCase):
    def test_all_true_roundtrip_reexports_without_dynamic_gather(self):
        source = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
        original = torch.export.export(_RoundTrip(all_true=True), (source,))
        expected = original.module()(source)
        target, receipt = reexport_static_mask_view(
            original, (source,), expected_rewrites=1
        )
        self.assertTrue(torch.equal(target.module()(source), expected))
        self.assertEqual(receipt["rewritten"], 1)
        self.assertNotEqual(
            receipt["source_export_sha256"], receipt["target_export_sha256"]
        )
        self.assertTrue(
            all(
                node.target != torch.ops.aten.index.Tensor
                for node in target.graph.nodes
            )
        )

    def test_data_dependent_mask_refuses_static_rewrite(self):
        source = torch.tensor([[[0.0, 1.0], [2.0, 3.0]]])
        original = torch.export.export(_RoundTrip(all_true=False), (source,))
        with self.assertRaisesRegex(ValueError, "rewrite count differs"):
            reexport_static_mask_view(original, (source,), expected_rewrites=1)
