# TinyLlama

The TinyLlama-1.1B-Chat-v1.0 architecture (config vendored in `workload.toml`) with
weights drawn from `seed` and `num_hidden_layers` decoder layers (default 2 of 22). No
Hugging Face download is needed.

Programs, chosen with `programs`:

- `forward` (default): `[1, seq_len]` token ids to logits, without a cache.
- `prefill` + `decode`: a fixed-capacity KV-cache session. `prefill` maps
  `[1, prefill_tokens]` token ids to the last logits, the cache
  `[2, layers, 1, kv_heads, prefill_tokens + decode_tokens, head_dim]` and per-layer
  positions; `decode` maps one token, the cache and positions to the next logits, cache
  and positions. Cache updates are a padded prefill and a masked select, so both
  programs have static shapes. decode's cache and positions are bound to prefill's.

```sh
m2m capture tiny_llama --format int8 --out out/tiny_llama/int8
m2m capture tiny_llama --format int8 --set 'programs=["prefill","decode"]' --out out/tiny_llama/session-int8
```
