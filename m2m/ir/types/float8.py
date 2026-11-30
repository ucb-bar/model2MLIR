"""Map exact PyTorch FP8 storage formats to the standard xDSL 0.72 types."""

from xdsl.dialects.builtin import Float8E4M3FNType, Float8E5M2Type

__all__ = ["Float8E4M3FNType", "Float8E5M2Type", "torch_fp8_type"]


def torch_fp8_type(dtype):
    """Preserve only exact supported framework formats; unknown FP8 refuses."""
    import torch

    if dtype is torch.float8_e4m3fn:
        return Float8E4M3FNType()
    if dtype is torch.float8_e5m2:
        return Float8E5M2Type()
    if str(dtype).startswith("torch.float8_"):
        raise ValueError("unsupported FP8 storage format: " + str(dtype))
    return None
