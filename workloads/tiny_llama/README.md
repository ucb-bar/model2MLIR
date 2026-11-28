# TinyLlama

The TinyLlama-1.1B-Chat-v1.0 architecture (config vendored in `workload.toml`) with
weights drawn from `seed` and `num_hidden_layers` decoder layers (default 2 of 22). One
program, `forward`, maps `[1, seq_len]` token ids to logits without a KV cache. No
Hugging Face download is needed.

```sh
m2m capture tiny_llama --format int8 --out out/tiny_llama/int8
m2m capture tiny_llama --format fp32 --set num_hidden_layers=22 --out out/tiny_llama/fp32-full
```
