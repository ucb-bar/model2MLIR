# Workloads

Each directory holds a `workload.toml` (`m2m.workload.v1`) and the `model.py` it names.
`build(params, *, seed)` returns the programs to capture; everything that changes the
captured program is a parameter, overridable with `--set key=value`.

| Workload | Programs | Default size |
| --- | --- | --- |
| `resnet50_v1_5` | `forward` | full depth, 224x224 |
| `tiny_llama` | `forward` (logits, no KV cache) | 2 of 22 layers, 8 tokens |
| `smolvla` | `denoise_step` | 2 VLM, 2 expert and 2 vision layers, 512x512 |

All weights and inputs are seeded random values: the captures exercise lowering, not
model accuracy. Create an environment with a workload's requirements with
`m2m env <workload>`.
