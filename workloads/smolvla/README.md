# SmolVLA

LeRobot 0.5.1 `VLAFlowMatching` with weights drawn from `seed`, reduced to `vlm_layers`
text layers, `expert_layers` action-expert layers and `vision_layers` SigLIP layers.
One program, `denoise_step`, encodes the prefix (image, language tokens, state) and
computes one flow-matching velocity for the noisy action chunk.

LeRobot 0.5.1 imports `diffusers`, which needs `torchao==0.15.0`. Building the model
reads the `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` configuration and processor
(about 5 MB, revision `4cde9d208e19519c36917aa170fffc7e381aa0ad` when this was written)
through `HF_HOME`; no weights are downloaded.

```sh
m2m capture smolvla --format int8 --out out/smolvla/int8
```
