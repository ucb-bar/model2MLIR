# smolVLA (lerobot)

## Pretrained Atlas shape evidence

`probe_geometry.py` executes one prefix and one flow step from the pinned
pretrained `lerobot/smolvla_base` checkpoint with seed 0. It records each
Linear/Conv2d geometry, module boundary, input hash, and observed attention
call. `make_first_cases.py` combines that receipt with a three-stage
model2MLIR session bundle to select the small committed
[`first_cases.json`](first_cases.json) inventory. The inventory includes
the patch convolution, expert projection, QK/PV attention, and vision layer 0.
It records graph operators from the unquantized capture and does not claim
Atlas quantization, compilation, or board execution.

Use a task-local `HF_HOME` and pass the geometry and session paths explicitly.
The checkpoint revision and both model-file hashes are recorded in the
manifest. Regenerate the manifest when source code, checkpoint, inputs, or
capture changes; the generator checks that its selected shapes are present.

`export_atlas_gate_panel.py` uses the Atlas TorchAO `AtlasE8M0Linear` transform
on the captured expert layer-0 gate projection. It emits a committed 32×32×32
[`panel.npz`](fixtures/gate32/panel.npz) and
[`receipt.json`](fixtures/gate32/receipt.json). The FP8 operand codes match an
independent `ml_dtypes` implementation exactly at E8M0 codes 121/115. The
included ordered BF16 result is a candidate arithmetic reference: the exact
MXU scale placement and output must be checked against the pinned Atlas model
before this fixture may run on the board. The full projection and layer remain
unqualified in `first_cases.json`.

The initial 121/115 codes produce FP8 bytes outside MXU0's capped input set
over the complete source operands. They remain a separate MXU1 candidate.
`export_atlas_gate_panel.py --target mxu0_capped` selects the first larger
E8M0 codes whose complete activation and weight tensors contain only MXU0
admitted bytes (`0`, `8..119`, `136..247`). The resulting
[`gate32_mxu0_domain`](fixtures/gate32_mxu0_domain/receipt.json) candidate
uses codes 122/116 and passes an independent byte comparison. The corresponding
Merlin/Atlas-MLIR gate-tile programs have separate model and SoC board receipts;
this frontend fixture alone does not qualify a full projection or layer.

`export_atlas_attention_panel.py` also captures the first expert QK and PV
matmul operands from the same seeded pretrained flow step. Its committed
[`attention32_mxu0_domain`](fixtures/attention32_mxu0_domain/receipt.json)
fixture contains a 32×32×32 head-0 panel for each operation. Arrays named
`qk_lhs_fp8`/`qk_rhs_fp8` and `pv_lhs_fp8`/`pv_rhs_fp8` are row-major E4M3FN
bytes; each RHS is already in K×N matmul order. The receipt supplies E8M0
codes, raw source tensor hashes, FP32 source partial products, FP32
format-only products, and their errors. The generator uses Atlas's TorchAO
FP8 pack and independently checks each byte against `ml_dtypes`; it checks
MXU0 admission over the complete selected head-0 operands.

Each panel contains only the first 32 terms of its original reduction. QK's
full reduction has width 64; PV's has width 163. PV's left operand comes from
the pretrained model's full-key softmax, so a new 32-key softmax on Atlas will
produce different probabilities. These arrays support separate contraction
bringup and an honest source comparison; they do not establish a connected
attention layer, accumulation order, softmax lowering, or device accuracy.
For a connected device test, keep QK, scale, mask, softmax, and PV resident on
Atlas, and compare against a reference for the exact key-selection policy.

`export_atlas_patch_panel.py` captures the pretrained vision patch embedding's
flattened Conv2d weight and a seeded model-ready image. Its
[`patch32_mxu0`](fixtures/patch32_mxu0/receipt.json) fixture contains the first
32 patches, 32 filters, and 32 of 768 reduction elements, with TorchAO E4M3
weight code 116 and activation code 120. The exact two-row BF16 image strip
and source bias are retained so a device gather and post-reduction epilogue
can be qualified later. The fixture gathers its patch panel offline; it is a
partial contraction test, not a device-resident Conv2d implementation.

For a connected layer, pack immutable pretrained weights once with Atlas
TorchAO and retain their FP8 bytes and E8M0 scales as device parameters.
Perform activation packing at the device contraction boundary, retain
intermediate attention/MLP tensors on device, and keep VPU epilogues attached
to their producers. Only RoPE preparation may use host numerical arithmetic;
every host transfer is an explicit measured boundary. Neither panel recipe
licenses host FP8 repacking or host arithmetic between device operations.

## Pinned full-session Atlas TorchAO capture

`plan_atlas_quantization.py` calibrates every Linear reached by one pinned
pretrained prefix and ten recurrent flow steps. It chooses the smallest legal
E8M0 scale code from observed activation and weight maxima, records the exact
per-module choices, and runs the `atlas_e8m0_fp8_linear` TorchAO transform.
The language-model output head is the one uncalled Linear in this action
session; its FQN is explicitly left unquantized and must stay uncalled.
The policy is scoped to `nn.Linear`: the source model also has one Conv2d,
25 LayerNorm, and two Embedding modules. Their compiler placement and
numerical behavior require separate qualification; the policy receipt does
not classify them as Atlas executable or host fallback.

From this repository root, with the pinned checkpoint already cached and the
SmolVLA environment installed:

```bash
export M2M_SMOLVLA_PRETRAINED=1 M2M_SMOLVLA_SESSION=e2e
export HF_HOME=/path/to/pinned/huggingface-cache
PYTHONDONTWRITEBYTECODE=1 python workloads/smolvla/plan_atlas_quantization.py \
  --out "$TMPDIR/smolvla-atlas-quantized" --seed 0 --threads 8 --capture
```

The output includes `plan.json`, three stage bundles, a bundle-integrity
receipt, and `quantization_quality.json` comparing the full ten-step quantized
eager trajectory against the source trajectory. The synthetic seed-0 capture
selected 302 Linear modules (186 prefix, 116 flow), with zero opaque operations
in model2MLIR. It yielded 2.32% trajectory RMS error and 4.08% last-step RMS
error, both relative to the source RMS. These are source-quantization and
capture results. They do not establish Atlas compilation, numerical equality
on the target, or physical execution.

Small committed evidence for that run is in
[`fixtures/full_session_seed0`](fixtures/full_session_seed0): exact per-site
scale choices and input hashes, source session contract, numerical quality,
and a file index for the generated bundle. The bundle's large model and
weight files remain task-local. `capture_bundle_index.json` is an evidence
index, not a standalone bundle.

`export_full_session_gate.py --plan fixtures/full_session_seed0/plan.json
--out "$TMPDIR/gate-full-session-n128" --n 128` records the first flow step's
pretrained M50×N128×K720 gate activation and TorchAO-packed weights. The
committed [`gate_n128.npz`](fixtures/full_session_seed0/gate_n128.npz) and
[`gate_n128_receipt.json`](fixtures/full_session_seed0/gate_n128_receipt.json)
are bound to the full-session scale pair 121/115, with independent FP8 byte
checks. This is a **single-site source-input** fixture: it takes the gate
activation from the FP32 source flow and applies TorchAO at that gate only.
It does not claim that preceding quantized layers produce the same input.

`export_quantized_chain_gate.py` instead applies the complete 302-Linear
TorchAO policy, runs the quantized prefix and first flow step, and hooks the
same gate. Its committed
[`gate_n128_quantized_chain.npz`](fixtures/full_session_seed0/gate_n128_quantized_chain.npz)
and [receipt](fixtures/full_session_seed0/gate_n128_quantized_chain_receipt.json)
bind the gate activation to the quantized prefix cache in the exported flow
stage bundle. The packed weights are identical, but 15,720 of 36,000 gate
activation FP8 bytes differ from the source-input fixture. This is the input
to use for a chained quantized gate compiler test. Both fixtures are for
compiler-generated kernels; the existing
MXU0-domain 122/116 gate panel and any ablations based on it are separate
quantizations.

With the same pinned environment as above, regenerate the chained fixture:

```bash
PYTHONDONTWRITEBYTECODE=1 python workloads/smolvla/export_quantized_chain_gate.py \
  --plan workloads/smolvla/fixtures/full_session_seed0/plan.json \
  --source-fixture workloads/smolvla/fixtures/full_session_seed0/gate_n128.npz \
  --captured-session "$TMPDIR/smolvla-atlas-quantized/session" \
  --out "$TMPDIR/gate-n128-quantized-chain"
```

The two neural stage bundles each carry about 705 MiB of packed weights.
Their prefix KV cache alone is 4,628,480 bytes in source FP32, exceeding the
bringup chip's 1 MiB VMEM even if reduced to one byte per element. A physical
no-DRAM run therefore needs compiler-generated streamed phases with explicit
state and transfer receipts; it cannot treat either stage bundle as a resident
board program. VPU activation packing remains in the captured graph, while
immutable packed weights are produced once by TorchAO.

smolVLA `VLAFlowMatching`: SmolVLM2-500M backbone + action expert (~0.45B params).
Capture unit: one flow-matching `denoise_step` (prefix pass + one expert pass), with one camera.

## Local smoke capture

Run from the model2MLIR repository root. The loader uses random weights unless
`M2M_SMOLVLA_PRETRAINED=1`; this command captures one denoise step, not a full
three-stage action session.

```bash
uv venv workloads/smolvla/.venv --python 3.12
uv pip install --python workloads/smolvla/.venv/bin/python 'lerobot[smolvla]==0.5.1' xdsl structlog ml_dtypes
uv pip install --python workloads/smolvla/.venv/bin/python -e . --no-deps
```

```bash
workloads/smolvla/.venv/bin/python - <<'PY'
import os
import sys
from pathlib import Path
import m2m

os.environ.pop("M2M_SMOLVLA_SESSION", None)
sys.path.insert(0, "workloads/smolvla")
from loader import get_model_and_inputs

model, inputs = get_model_and_inputs()
result = m2m.convert(model, inputs)
assert result.ok
output = Path("workloads/smolvla/smolvla.mlir")
output.write_text(result.mlir_text)
print(output, result.path_taken)
PY
```

The generic workload driver can instead invoke the loader's three-program
session contract: `python workloads/capture.py smolvla --formats fp32`.
It reads `capture.toml`, writes `workloads/smolvla/smolvla_session/` with separate
stage MLIR and capture receipts. This is the loader's three-stage capture path,
not the small smoke command above. An offline run with the full checkpoint and
synthetic inputs produced all three stage bundles with zero opaque operations;
each stage also lowered to LLVM IR. Those checks did not execute compiled code.
The `fp32` format label selects the capture request; it does not cast every
internal operation to FP32. The prefix and flow stages retain BF16 operations.

## Status

Merlin's separate session capture treats `prefix_encode`, recurrent `flow_denoise`, and
`action_decode` as separate programs. Capturing or lowering them is not evidence
of accelerator execution or full-model numerical accuracy. Stage receipts do
not establish frontend source closure. New captures made through the generic
driver include `bundle_integrity.json`, which byte-binds the root session
contract and all root/stage files, including session artifacts. The driver
verifies this receipt before reporting capture success. The earlier offline
capture predates this receipt and is not retroactively certified by it; file
integrity still does not prove source closure or numerical execution.

For a fresh stagewise PT2E capture, `m2m.capture.source_closure.make_source_snapshot`
can record explicit, disjoint owners for the M2M package, loader, model code and
checkpoint files, and runtime support files. Pass that snapshot as
`source_snapshot=` to `quantize_stagewise_pt2e_session`; the stagewise writer
rechecks exact membership, hashes, and links before and after conversion, and
binds `source-snapshot.json` to the stage receipts. An independent process can
recheck current inputs with
`python m2m/capture/source_closure.py <new-bundle> --bundle`. Keep the output
outside all owned roots and prevent Python from writing bytecode into them.
This is an input snapshot, not a capture-process source closure:
only a separately sealed, network-disabled execution and replay verifier can
establish that every runtime read came from those owners. The binding's
`source_closure_verified` remains false, and old diagnostic bundles cannot be
upgraded retroactively.

PT2E models may store a weight as `i8` while dequantizing it to `bf16` before a
floating contraction. Such a contraction is **not** an `i8 x i8 -> i32` operation.
The frontend preserves its typed `quant_ext.dequantize_per_tensor` operations
instead of silently relabeling it as W8A8.

For an `i8 x i8 -> i32` accelerator, a legal W8A8 rewrite must have a target
datapath for the integer contraction, valid frozen qparams and geometry, and an
explicit numerical contract for changing the source evaluation order. BF16 Q/DQ
rounds *each operand before* the floating contraction; integer accumulation then
FP32 scaling does not preserve that result. A four-element exported PT2E example
in `tests/test_pt2e_channel.py` differs by about 0.0075, and the integerizer
therefore refuses it with the observed dtype recorded. An explicit precision
conversion followed by a measured model accuracy gate would be a new program,
not an implicit consequence of selecting `int8` in a capture command.

New integerization receipts classify every selected contraction under
`precision_decisions`: `integerized_i32` records an actual integer graph rewrite,
`preserve_float_qdq` records a source-precision floating path, and `unresolved`
records other refusals. `precision_decision_counts` totals those rows. A mixed
exported-graph test exercises one FP32 Q/DQ integer rewrite beside one preserved
BF16 Q/DQ linear. Neither receipt classifies a node as device-executable. For an
int8-only target, the preserved BF16 paths need a qualified host placement with
explicit data transfers, or an explicit precision conversion with its own
numerical gate. Consumers must treat `quantized_contractions_remaining` as a
refusal gate for an all-W8A8 claim. A full session also requires an independent
numerical reference, host/device partition and transfer checks, and target
execution.

### Full vision q projection MXU1 oracle

`vision_mxu1_dense_oracle.c` checks the captured layer 0 q projection's
1024×768×768 bias-free contraction. It reads the exact captured FP8 A and W
arrays as row-major bytes, evaluates each K32 step using the MXU1 cap448
BF16-seeded arithmetic, and applies the source's signed exponents −5 and −10.
This is a host verification oracle; Merlin and Atlas-MLIR generate the device
program. The pinned input hashes, oracle output hash, and full dense
`npu_model` comparison are recorded in
`fixtures/full_session_seed0/vision_qproj_mxu1_oracle_receipt.json`.

To reproduce from the two raw FP8 arrays extracted from the captured NPZ:

```sh
gcc -O3 -fopenmp -std=c11 -Wall -Wextra -Werror \
  workloads/smolvla/vision_mxu1_dense_oracle.c -o vision_mxu1_dense_oracle
OMP_NUM_THREADS=12 ./vision_mxu1_dense_oracle activation.fp8 weight.fp8 output.bf16
sha256sum output.bf16
```

The receipt covers the contraction and output exponent restoration. It does not
include the q projection bias or claim full model equivalence.
