# Quantization recipes

`m2m capture --format int8` quantizes every selected `conv2d` and `linear` with
TorchAO PT2E: a static per-tensor activation scale and a static weight scale per
tensor or per output channel, both symmetric int8. Each contraction result stays
f32; the next contraction quantizes its own input. The quantized contractions are
then rewritten as integer contractions (`m2m.quantize.integerize`).

## `m2m.quant_recipe.v1`

```json
{
  "schema": "m2m.quant_recipe.v1",
  "activation": {"dtype": "int8", "granularity": "tensor", "symmetric": true,
                 "observer": "histogram", "quant_min": -128, "quant_max": 127},
  "weight": {"dtype": "int8", "granularity": "channel", "symmetric": true,
             "observer": "minmax", "quant_min": -127, "quant_max": 127,
             "channels_per_scale": 16},
  "families": ["contraction"],
  "bias": "float",
  "select": {"include": ["*"], "exclude": ["fc"]},
  "calibration": {"samples": 8, "observer_epsilon": 0.000244140625}
}
```

- `families`: `contraction` (required) and optionally `activation_contraction`, which spells
  fused attention as `Q @ K^T`, softmax, `P @ V` and quantizes every matmul between two
  run-time activations with the activation spec on both operands (static per-tensor scales).
- `activation.observer`: `histogram` (L2-optimal range) or `minmax`.
- `weight.channels_per_scale`: channel scales shared by each group of that many
  output channels (the largest range in the group, so no channel clips).
- `bias`: `float`, or `accumulator_grid` to round each bias to
  `round_half_even(b / (s_x * s_w))` accumulator steps.
- `select`: `fnmatch` patterns over the deepest owning module path (`prov.fqn`).
- `calibration.samples`: how many of the workload's calibration samples are observed.

Without `--recipe`, the default is the example above without `channels_per_scale` and
`exclude`.

## Merlin `quant_recipe_v1`

A Merlin recipe is projected onto the native schema:

| Merlin field | Treatment |
| --- | --- |
| `activation`, `weight`, `families` (`contraction`, `activation_contraction`), `bias_domain`, `accumulator_dtype` (`int32`), `status` (`derived`), `framework_capture_policy.calibration_count` and `observer_epsilon` | consumed |
| `why`, `methodology`, `recipe_sha256`, `target`, `unit`, `unquantized`, `underivable`, `float_island`, `software_numerical_engine`, `recovery` (all false) | recorded in `bundle.json` |
| every other field (`epilogue`, `software_admission`, `operand_sum_grid`, `dynamic`, `integer_mean`, ...), other families, active `recovery` | refused; with `--drop-extensions`, dropped and listed in `bundle.json` |

Dropped fields describe target-shaped integer rewrites (requantizing epilogues,
shared-grid residual sums, per-head activation-contraction scales). A capture without them
is a portable W8A8 program, not the program those fields describe.
