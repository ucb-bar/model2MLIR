"""Imported random operators draw PyTorch's numbers from the generator state at import."""

import numpy as np
import pytest
import torch
from tests.test_activation_boundary_semantics import native_activation

from m2m import convert

aten = torch.ops.aten
EDGES = torch.tensor([[1.0, -1.0, torch.nan, torch.inf, -0.0], [-2.0, 3.0, 4.0, -torch.inf, 5.0]])


class Results(torch.nn.Module):
    """The results of ``fn``, flat and in f64."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return torch.cat([result.reshape(-1).double() for result in self.fn(x)])


CASES = {
    # The state is filled again within a draw, between two and more than once in one.
    "rand": lambda x: (torch.rand(2, 5), torch.rand(()), torch.rand(0, 3), torch.rand(613), torch.rand(1400)),
    # Pairs, of which one number stays for the next call, also across another operator.
    "randn_pairs": lambda x: (torch.randn(3), torch.rand(2), torch.randn(4), torch.randn(()), torch.randn(0), torch.randn(1)),
    "randn_blocks": lambda x: (torch.randn(16), torch.randn(1), torch.randn(5, 7), torch.randn(1)),
    "randperm": lambda x: (torch.randperm(9), torch.randperm(0), torch.randperm(1), torch.randperm(700)),
    "dropout": lambda x: (*aten.native_dropout(x, 0.3, True), torch.rand(2)),
    "dropout_without_mode": lambda x: (*aten.native_dropout(x, 0.0, None), torch.rand(2)),
    "dropout_all": lambda x: (*aten.native_dropout(x, 1.0, True), torch.rand(2)),
    "dropout_in_evaluation": lambda x: (*aten.native_dropout(x, 0.3, False), torch.rand(2)),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("drawn", [0, 3])
def test_the_program_draws_what_pytorch_draws(tmp_path, name, drawn):
    model = Results(CASES[name])
    torch.manual_seed(2**40 + 7)
    torch.randn(drawn)
    state = torch.get_rng_state()
    expected = model(EDGES).numpy()
    torch.set_rng_state(state)
    actual = native_activation(tmp_path, model, EDGES.numpy(), "-O2")
    if name == "randn_blocks":  # The vector logarithm and cosine round differently.
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        return
    np.testing.assert_array_equal(actual, expected)
    number = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(actual[number]), np.signbit(expected[number]))


def _unread(x):
    torch.rand(3)
    return (torch.rand(3),)


def _unread_in_autocast(x):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.rand(3)
        y = x @ x.mT
    return y.float().sum() + torch.rand(3)


def _in_a_loop(x):
    return torch.while_loop(lambda i, y: i < 3, lambda i, y: (i + 1, y + torch.rand(2, 5)), (torch.tensor(0), x))


@pytest.mark.parametrize("fn,reason", [
    (lambda x: (torch.rand(3, dtype=torch.float64),), "aten.rand.default is lowered only for torch.float32"),
    (lambda x: (torch.randn(3, dtype=torch.float64),), "aten.randn.default is lowered only for torch.float32"),
    (lambda x: (torch.randperm(3, dtype=torch.int32),), "aten.randperm.default is lowered only for torch.int64"),
    (lambda x: aten.native_dropout(x.double(), 0.5, True), "native_dropout.default is lowered only for torch.float32"),
    (lambda x: aten.native_dropout(x[:0], 0.5, True), "not lowered for an empty input"),
    (lambda x: aten.native_dropout(x.mT, 0.5, True), "only for a contiguous input"),
    (_unread, "a random draw that nothing reads was removed"),
    (_unread_in_autocast, "a random draw that nothing reads was removed"),
])
def test_what_would_not_give_pytorchs_draws_is_refused_by_name(fn, reason):
    with pytest.raises(ValueError, match=reason):
        convert(Results(fn), (EDGES,))


def test_a_draw_in_a_loop_body_is_not_lowered():
    assert convert(Results(_in_a_loop), (EDGES,)).opaque_calls


def test_a_mask_that_pytorch_draws_with_mkl_is_refused(monkeypatch):
    monkeypatch.setattr("m2m.ir.cpu_random._bernoulli_reads_the_generator", lambda: False)
    with pytest.raises(ValueError, match="draws its mask with MKL"):
        convert(Results(CASES["dropout"]), (EDGES,))
