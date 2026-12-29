# Workloads

Each directory holds a `workload.toml` (`m2m.workload`) and the `model.py` it names.
`build(params, *, seed)` returns the programs to capture; everything that changes the
captured program is a parameter (overridable with `--set key=value`) or the
`[environment]` table (the ATen CPU kernel set, `cpu_capability`).

| Workload | Programs | Weights | Input | Calibration |
| --- | --- | --- | --- | --- |
| `resnet50_v1_5` | `forward` | torchvision `IMAGENET1K_V2` | seeded synthetic image | `calibration` (`images` `[N,1,3,224,224]` .npz), else seeded random |
| `resnet18` | `forward` | torchvision `IMAGENET1K_V1` | as `resnet50_v1_5`, edge `image_size` | as `resnet50_v1_5`, the centre of each image |
| `tiny_llama` | `prefill`, `decode` (fixed-capacity KV-cache session) | `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, 22 layers | seeded token stream (32 prefill + 1 decode token) | `calibration_tokens` (`input_ids` `[segments, tokens]` .npz), else a seeded random corpus |
| `smolvla` | `prefix_encode`, `flow_denoise`, `action_decode` | `lerobot/smolvla_base`, held in f32 | `observation` .npz, else seeded random | the example inputs |

Checkpoints are pinned by revision and read offline from `HF_HOME`/`TORCH_HOME`;
`weights = "random"` builds the same architecture with seeded random weights (and, for
tests, `num_hidden_layers` or `vlm_layers`/`expert_layers`/`vision_layers` reduce depth).
`tiny_llama` applies float-equivalent range transforms before capture
(`[params.conditioning]`: outlier channel splitting, SmoothQuant, gated-width padding).

A session's programs are captured in order. An input bound to an earlier program's result
(`bindings` in `bundle.json`) holds that program's floating-point output, so each stage is
captured on the model's own state.

`m2m env <workload>` creates an environment with a workload's requirements.
