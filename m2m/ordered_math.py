"""Source operations with an explicit floating-point evaluation order."""

import numpy as np
import torch


def ordered_matmul_shape(lhs, rhs):
    if len(lhs) < 2 or len(rhs) < 2:
        raise ValueError("ordered_matmul requires operands of rank at least two")
    if lhs[:-2] != rhs[:-2] or lhs[-1] != rhs[-2]:
        raise ValueError("ordered_matmul requires matching batch and reduction dimensions")
    return (*lhs[:-1], rhs[-1])


def _input_shape(lhs, rhs):
    for value in (lhs, rhs):
        if value.dtype != torch.float32 or value.device.type != "cpu" or value.layout != torch.strided:
            raise ValueError("ordered_matmul requires strided FP32 CPU operands")
    return ordered_matmul_shape(lhs.shape, rhs.shape)


def _fma32(lhs, rhs, acc):
    product = lhs * rhs
    total = product + acc
    # The binary32 product is exact in binary64. Recover the residual of the
    # addition and round inexact intermediate sums to odd before casting to
    # binary32. This prevents a second rounding from changing midpoint ties.
    product_is_larger = np.abs(product) >= np.abs(acc)
    large = np.where(product_is_larger, product, acc)
    small = np.where(product_is_larger, acc, product)
    residual = small - (total - large)
    even = (total.view(np.uint64) & np.uint64(1)) == 0
    adjust = even & np.isfinite(total) & (residual != 0)
    return np.where(adjust, np.nextafter(total, np.copysign(np.inf, residual)), total).astype(np.float32)


@torch.library.custom_op("m2m_math::ordered_matmul", mutates_args=())
def ordered_matmul(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Contract matching FP32 CPU matrix batches with ascending-K binary32 FMA.

    Each output starts at +0 and rounds to nearest-even after each fused
    multiply-add. This inference operation has no batch broadcasting.
    """
    shape = _input_shape(lhs, rhs)
    a = lhs.numpy(force=True).astype(np.float64)
    b = rhs.numpy(force=True).astype(np.float64)
    acc = np.zeros(shape, dtype=np.float32)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        for k in range(a.shape[-1]):
            acc = _fma32(a[..., k, None], b[..., None, k, :], acc)
    return torch.from_numpy(acc)


@ordered_matmul.register_fake
def _ordered_matmul_fake(lhs, rhs):
    return lhs.new_empty(_input_shape(lhs, rhs))


def ordered_attention(query, key, value, additive_mask, *, scale):
    """Run inference attention with ordered FP32 contractions and row softmax.

    Query, key and value have matching batch/head axes. The additive mask
    broadcasts over the scores. Rows of all negative infinity have zero
    probabilities, as in scaled dot-product attention.
    """
    if additive_mask is not None and additive_mask.dtype != torch.float32:
        raise ValueError("ordered_attention requires an FP32 additive attention mask")
    scores = ordered_matmul(query, key.transpose(-2, -1)) * scale
    if additive_mask is not None:
        scores = scores + additive_mask
    empty = torch.amax(scores, dim=-1, keepdim=True) == float("-inf")
    probabilities = torch.where(empty, 0.0, torch.softmax(scores, dim=-1))
    return ordered_matmul(probabilities, value), probabilities
