# Quantization recipes (`quant_recipe`)

`m2m capture --format int8 --recipe RECIPE.json` quantizes a workload as a `quant_recipe`
recipe describes. A recipe is data derived on the compiler side from a target (Merlin's
`quant_recipe.derive`); model2MLIR realizes it on the PyTorch program with TorchAO PT2E and
never names a target or a model. Without `--recipe`, the built-in default is a plain static
W8A8 recipe (`m2m.quantize.DEFAULT_RECIPE`).

Every field is either realized, recorded, or refused by name: a capture never drops a
numerical requirement silently. `recipe_sha256`, when present, must equal the content digest.

## Realized fields

| Field | Meaning |
| --- | --- |
| `activation` | int8, static, per-tensor, symmetric, `histogram` or `minmax` observer, `quant_min`/`quant_max` |
| `weight` | int8, static, symmetric, `minmax`, per `tensor` or `channel`; `channels_per_scale` shares one scale over each run of that many output channels (the largest range in the group); `rounding`: `nearest` (default) or `gptq`, which rounds conv2d and linear weights one input at a time and corrects the rest of the row with the calibration inputs' second moment |
| `families` | `contraction` (required: convolutions of one to three dimensions, linear, matmuls and `addmm` against a stored weight); `activation_contraction` (matmuls between two run-time activations; needs `dynamic`); `operand_sum`, `window_mean` (an add or mean on the activation grid, only where every reader is a quantized contraction) |
| `accumulator_dtype` | `int32` |
| `bias_domain` | `accumulator`: without an epilogue, each bias is rounded onto its accumulator grid `s_x * s_w` (`bias_grid` in `bundle.json`); `float`: left as is |
| `epilogue` | `integer_epilogue`: each contraction is rewritten as its output path computes it: unit-scale int8 operands, an int32 bias code preloaded into the accumulator, an optional rectifier, one f32 multiplier per output channel, uniform over `columns_per_scale` columns, and at a requantizing exit (every reader quantizes the value anyway) a quantize of scale one |
| `dynamic` | `dynamic_contractions` with `scales: static_heads`: every placed activation contraction becomes int8 products with one static scale per head, calibrated on the calibration samples; `planes` (`softmax_output`, `softmax_partner`, `operand`, `residual_operand`) carry an operand on up to three int8 planes; `site_agreement` is a per-site bar (cosine and relative RMS error against the float contraction of the site's own operands) the capture refuses to miss |
| `interlayer` | `integer_interlayer` with `rectified_zero: -128`: residual sums, their rectifiers, the max pool after a contraction and the mean over a stored image stay in int8. The sums a shortcut connects share one step, chosen for the least error of the integer sums themselves. A rectified value is stored as `value / step - 128`, so its clamp is the rectifier; an unpadded contraction that reads it adds the shift to its integer bias. A padded contraction reads zeros at its border, which a shifted value does not store as zero: where a block starts with one (two 3x3 convolutions per block), use `rectified_zero: 0`. A rectified value is then stored as `value / step` on half of the codes. Needs `operand_sum`, an epilogue and full int8 activations |
| `float_island` | operations held to at least fp32 |
| `framework_capture_policy` | `calibration_count` (samples observed; 100 when absent), `observer_epsilon`, and `rounding_samples` (how many of them GPTQ, bias correction and the shared steps read; all when absent) |
| `software_admission` | the operation rows a target admits: a site is quantized only when some row for its family is not contradicted by the observed signature (operand dtype, accumulator dtype, rank, layout, scale granularity) |
| `recovery` | `bias_correction`: add each channel's mean output error on the calibration inputs to its bias; every other step must be false |

Placement: a leaf `Linear` or `Conv` with a weight is a contraction site, a pooling module
a `window_mean` site; any other leaf module (a normalization, an unknown kind) keeps its
arithmetic in float. Arithmetic owned by a container (a residual add, attention's matmuls)
is placed by its own family.

## Recorded fields

`why`, `methodology`, `recipe_sha256`, `status` (must be `derived`), `target`, `unit`,
`unquantized`, `underivable` and `software_numerical_engine` are carried in `recipe.json`
but do not change the program.

## Refused fields

Anything else is refused with its name, notably the opt-in integer extensions of later
recipe variants: `output_quantization`, `accumulator_residual`, `integer_mean`,
`operand_sum_grid`, `projection_input_reuse`, `static_planes`, `numerical_selection`, a
host-float epilogue bias, a native context readout (`dynamic.context_output`), a
softmax-axis shift (`dynamic.smooth`) and other active `recovery` steps.

## The protocol recipes

`tests/fixtures/recipes/merlin_{resnet50,smolvla,tiny_llama}.json` are the recipes the
release workloads are deployed with (Merlin `examples/gemmini/protocol/recipes/`). With the
workloads' pinned checkpoints, inputs and calibration data they reproduce the int8
programs of Merlin's previous full-model pipeline exactly.

## Format policies (`format_policy`)

`m2m capture --format policy --recipe POLICY.json` gives every matrix product (`linear`, `matmul`, `mm`, `bmm`, and
the two products of an attention) the data formats its layer asks for. One program can mix low-precision floats,
block-scaled floats, int8 and plain floating point:

```json
{"schema": "format_policy",
 "formats": {
   "mxfp8": {"kind": "floating", "exponent_bits": 4, "mantissa_bits": 3, "signed": true, "specials": "nan_only",
             "scales": [{"type": {"kind": "floating", "exponent_bits": 8, "mantissa_bits": 0, "signed": false,
                                  "specials": "nan_only"}, "block": [["block", 32]]}]},
   "bf16": {"kind": "floating", "exponent_bits": 8, "mantissa_bits": 7, "signed": true, "specials": "ieee"}},
 "choices": {
   "mxfp8": {"a": "mxfp8", "b": "mxfp8", "c": "bf16", "axes": {"a": {"block": "k"}, "b": {"block": "k"}},
             "encode": {"a": {"mode": "floor", "max_exp": 1}, "b": {"mode": "rceil"}}},
   "float": null},
 "default": "mxfp8", "alternatives": {"float": ["head", "blocks.0.*"]}}
```

| Field | Meaning |
| --- | --- |
| `formats` | the encodings: a floating element type, or int8 and int32, each with at most one scale per block of elements. A block gives a size per axis; `null` is the whole axis, and an axis it does not name has one scale per index |
| `choices` | the formats of one product `A[m, k] @ B[k, n]`: `a`, `b` and the result `c`. `axes` binds an axis name of a block to `m`, `k` or `n`. `null` keeps the product in floating point |
| `encode` | options for `a` and for `b`. For block scales: `mode` (one of TorchAO's `ScaleCalculationMode`: `floor`, `ceil`, `even`, or the default `rceil`, which is also the default of TorchAO's MX inference config), `max_exp` or for `rceil` `max_pos` (what the largest magnitude of a block is scaled to; default: the largest value of the element type), and `smallest_peak`. For int8: `observer` and `quant_min` |
| `default`, `alternatives` | the choice of every layer, and the layers that take another one, as shell-style patterns over module paths. The first alternative with a matching pattern applies. A pattern that matches no product is an error |

Low-precision floats are encoded when the program runs, stored weights when it is captured. An int8 product uses
TorchAO's observers and the integer rewrite of a recipe, without its epilogue options. A codebook, a second scale level,
and a block that does not run along `k` are refused by name. Convolutions stay in floating point.

## Authored numerical contracts

An operation whose encoding or accumulation has no matching affine recipe can
use `m2m.quantize.authored.AuthoredQuantizer`. The caller binds an exact
functional overload, ATen or custom, an operand-admission check, and a callable
or PyTorch module that implements the selected contract. The callable must
support FakeTensor with the same output shapes and devices as the original
operation, including each result of a multi-result overload. A different output
dtype must be declared explicitly, one per result. When each site closes over
its own frozen parameters, the rule gives `bind`, which receives the admitted
node and returns that site's operation in place of `replacement`.

```python
from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule, rewrite

rule = AuthoredRule(torch.ops.aten.matmul.default, target_product, admits, "product")
deployed, sites = rewrite(torch.export.export(model, example_inputs), AuthoredQuantizer([rule]))
exported = torch.export.export(deployed, example_inputs)
```

The report records replacements and refusals with their source FX signatures.
This path uses TorchAO's quantizer and annotation interfaces for site selection.
The bound implementation owns materialization and any calibration state. It
does not run through TorchAO's generic observer insertion or affine Q/DQ
conversion. Capture the export with `as_authored` so model2MLIR imports the
arithmetic the caller supplied.
