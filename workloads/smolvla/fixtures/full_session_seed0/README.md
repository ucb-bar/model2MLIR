# Quantized SmolVLA source cutpoints

`plan.json` pins the seed0 pretrained SmolVLA source inputs and 302 selected
TorchAO Atlas E8M0/FP8 Linear sites (quantization ID
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`).
The input image is seeded synthetic data, not a camera sample.

`expert_qkv_attention.npz` is the first flow-step expert layer0 Q/K/V and
head0 attention source-value cutpoint. Its SHA256 is
`ebc95e1db5fd7763f63a18ac897f87833ede1493d6093b5d1206a33eb859274d`;
`expert_qkv_attention_receipt.json` lists each array shape and byte hash.
Q uses M50×N960×K720, and K/V each use M50×N320×K720. Their source
activation and weight scale codes are `[121,115]`. The fixture contains
source FP32 inputs/outputs, BF16 input words, independently verified FP8
activation bytes, and archived TorchAO FP8 weight bytes. It also holds the
actual post-RoPE head0 Q/K, V, mask, masked scores, softmax probabilities,
and attention output for 50 queries and 163 keys.
The boolean mask marks 6,925 of 8,150 score positions unmasked. In the
first 32 queries, it marks 4,144 of 5,216 positions unmasked. Work counts
for numerical attention operations must separate these source-valid score
positions from masked positions that a device program may still issue.

The replay checks all six original model inputs against `plan.json`, the
five prefix inputs against the archived stage, the complete quantized prefix
cache and four flow inputs against the captured session, and the first flow
output against `session_goldens.npz`. A temporary observer returns the
original eager softmax result unchanged; separate Torch recomputation of
head0 QK scaling, mask, softmax, and PV is bit-exact against that observer.
These are source-run numerical expectations, not Atlas BF16 or hardware
results. The source graph still needs authenticated TorchAO cast normalization
before full-stage Atlas compilation.

The replay entrypoint is `workloads/smolvla/export_quantized_vision_layer0.py`
with `--scope expert_qkv_attention`, `--plan` pointing to this directory's
`plan.json`, and `--captured-session` pointing to the pinned
`quant-capture-v2/session` bundle in the source task. `--scope vision_layer0`
replays the full M1024 vision layer0 q projection and fc1 source values;
its 26 MiB fixture is retained in the managed task `.tmp` and identified
by committed `vision_layer0_quantized_receipt.json`.
