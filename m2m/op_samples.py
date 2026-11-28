"""Export upstream OpInfo samples without maintaining a target operator table."""

import json
from itertools import islice

import torch
from torch.utils import _pytree
from xdsl.utils.exceptions import VerifyException

from .api import convert


def probe(names, dtype, limit, out):
    from torch.testing._internal.common_methods_invocations import op_db

    if limit < 1 or not names:
        raise ValueError("select at least one OpInfo name and a positive sample limit")
    ops = [op for op in op_db if op.name in names]
    if missing := set(names) - {op.name for op in ops}:
        raise ValueError(f"unknown OpInfo names {sorted(missing)}")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for op in ops:
        if dtype not in op.supported_dtypes("cpu"):
            rows.append(
                {
                    "name": op.name,
                    "variant": op.variant_test_name,
                    "status": "unsupported_sample_dtype",
                }
            )
            continue
        torch.manual_seed(0)
        samples = op.sample_inputs("cpu", dtype, requires_grad=False)
        for index, sample in enumerate(islice(samples, limit)):
            row = {"name": op.name, "variant": op.variant_test_name, "index": index}
            rows.append(row)
            leaves, tree = _pytree.tree_flatten(
                ((sample.input, *sample.args), sample.kwargs)
            )
            inputs = tuple(v for v in leaves if isinstance(v, torch.Tensor))

            # Tensors are formal inputs. Non-tensor options are the sample's
            # constants and must survive export unchanged.
            class Witness(torch.nn.Module):
                def forward(self, *args):
                    tensors = iter(args)
                    values = [
                        next(tensors) if isinstance(v, torch.Tensor) else v
                        for v in leaves
                    ]
                    positional, keywords = _pytree.tree_unflatten(values, tree)
                    return op.op(*positional, **keywords)

            try:
                result = convert(Witness(), inputs)
                result.module.verify()
            except (
                RuntimeError,
                ValueError,
                TypeError,
                NotImplementedError,
                VerifyException,
            ) as exc:
                row.update(status="capture_refused", reason=str(exc))
                continue
            path = f"sample-{len(rows)}.mlir"
            (out / path).write_text(result.mlir_text)
            row.update(
                status="opaque" if result.opaque_calls else "exported",
                program=path,
                opaque=result.opaque_calls,
                sites=result.original_aten_sites,
            )
    report = {
        "schema": "m2m.op_samples.v1",
        "torch": str(torch.__version__),
        "dtype": str(dtype),
        "sample_limit_per_variant": limit,
        "seed": 0,
        "samples": rows,
    }
    (out / "samples.json").write_text(json.dumps(report, indent=2))
    return report
