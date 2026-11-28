# SmolVLA

`lerobot/smolvla_base` (revision pinned in `workload.toml`, read offline from `HF_HOME`
together with `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`), held in float32, as a
three-program session:

- `prefix_encode` returns the prefix pad mask and KV cache of the image, language tokens
  and state;
- `flow_denoise` is one Euler step over them (run `num_steps` times, its flow state and
  timestep bound to its own results);
- `action_decode` returns the action chunk of the final flow state.

The observation is `observation` (an `.npz` with `image`, `image_mask`,
`language_tokens`, `language_mask`, `state` and the flow's start `noise`) or a seeded
random one; each stage calibrates on its own example inputs. `weights = "random"` builds
the structure with seeded random weights, reduced to `vlm_layers` text layers,
`expert_layers` action-expert layers and `vision_layers` SigLIP layers (reading only the
SmolVLM2 configuration and processor).

LeRobot 0.5.1 imports `diffusers`, which needs `torchao==0.15.0`.

```sh
HF_HOME=... m2m capture smolvla --format int8 --recipe tests/fixtures/recipes/merlin_smolvla.json \
    --set observation=observation.npz --out out/smolvla/int8
```
