# TinyLlama

`TinyLlama/TinyLlama-1.1B-Chat-v1.0` (revision pinned in `workload.toml`, read offline
from `HF_HOME`), all 22 decoder layers, as a fixed-capacity KV-cache session:

- `prefill` maps `[1, prefill_tokens]` token ids to the last logits, the cache
  `[2, layers, 1, kv_heads, prefill_tokens + decode_tokens, head_dim]` and per-layer
  positions;
- `decode` maps one token, the cache and positions to the next logits, cache and
  positions. Its cache and positions are bound to prefill's results.

Cache updates are a padded prefill and a masked select, so both programs have static
shapes. The session's tokens are a seeded random stream. Calibration reads
`calibration_tokens` (`input_ids` `[segments, tokens]`): prefill observes each segment's
prefix, decode the float recurrence over each segment's continuation (teacher forced,
every `calibration_decode_stride`-th step).

Before capture, `[params.conditioning]` applies float-equivalent range transforms with
statistics from the first `statistics_segments` calibration prefixes: outlier channel
splitting of the gated MLPs (`split_ratio` x the median channel), SmoothQuant
(`smooth_alpha` over `smooth_groups`) and zero-padding of the MLP widths to
`width_buckets` shared widths (multiples of `width_align`). The model computes the same
function in floating point; only the ranges the int8 quantization sees change.

```sh
HF_HOME=... m2m capture tiny_llama --format int8 --recipe tests/fixtures/recipes/merlin_tiny_llama.json \
    --set calibration_tokens=tokens.npz --out out/tiny_llama/int8
m2m capture tiny_llama --format int8 --set weights=random --set num_hidden_layers=2 --out out/tiny_llama/small
```

`--set attention_arithmetic=ordered_fp32` authors both attention contractions
with an ascending-K FP32 fused multiply-add in prefill and decode. The
default uses the framework's attention. The ordered profile is a distinct
source program and applies to conditioning, calibration, and captured
execution. Use a recipe without the optional static-head attention rewrite
with this profile. The recipe's static weight quantization still applies to
the projection layers. Compare session logits against the original FP32 model
and verify the compiled recurrence against this quantized source.

`--set rotary_arithmetic=static_table` evaluates the source's FP32 sine and
cosine once for every position in the authored cache capacity. Both phases
gather the resulting constants by position. This keeps the same coefficients
across native math libraries, including when small cache differences could
change a later INT8 code. The profile requires input-independent rotary
frequencies and is specific to the declared cache extent.
