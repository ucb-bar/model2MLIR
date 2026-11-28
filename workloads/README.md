# Workloads

Each directory holds a `workload.toml` (`m2m.workload.v1`) and the `model.py` it names.
`build(params, *, seed)` returns the programs to capture; everything that changes the
captured program is a parameter, overridable with `--set key=value`.

| Workload | Programs (default first) | Default size |
| --- | --- | --- |
| `resnet50_v1_5` | `forward` | full depth, 224x224 |
| `tiny_llama` | `forward` (logits, no cache); or `prefill` + `decode` (KV-cache session) | 2 of 22 layers; 8 tokens, or 32 prefill + 32 decode |
| `smolvla` | `denoise_step`; or `prefix_encode` + `flow_denoise` + `action_decode` | 2 VLM, 2 expert and 2 vision layers, 512x512 |

A session is selected with `--set`, for example
`m2m capture tiny_llama --format int8 --set 'programs=["prefill","decode"]' --out ...`.
Its programs are captured in order, and an input bound to an earlier program's result
(`bindings` in `bundle.json`) holds that program's captured output, so the bundle is
one consistent run.

All weights and inputs are seeded random values: the captures exercise lowering, not
model accuracy. Create an environment with a workload's requirements with
`m2m env <workload>`.
