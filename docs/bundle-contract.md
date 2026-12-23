# `m2m.bundle`: the capture bundle

A bundle is what `m2m capture` writes and what Merlin's frontend reads. It is the
complete interface between the two: a consumer never imports `m2m`.

## Layout

```
<bundle>/
  bundle.json                       manifest; read it first
  workload.toml                     the resolved workload configuration (after --set)
  recipe.json                       int8 and policy: the applied quant_recipe or format_policy (docs/recipe.md)
  programs/<name>/
    model.mlir                      one public func.func @forward, MLIR generic form
    weights.safetensors             every non-input argument, keyed by argument name
    inputs.npz                      every user input, keyed by argument name
    outputs.npz                     golden outputs out0, out1, ... of the converted program
    reference_fp32.npz              int8 and policy: the float program's outputs on the same inputs
    int8_conversions.npz            when marked: c0, c1, ... for the float -> int8 conversions
    source.pt2                     optional: deployed PyTorch export from --keep-exports
    pytorch.fx.py                  optional: original FX text from --emit-fx
    torchao.fx.py                  optional: converted PT2E FX text, when produced
    deployed.fx.py                 optional: deployed int8 FX text from --emit-fx
  inspect/                          written by `m2m inspect`; not part of the contract
```

A program with E4M3FN or BF16 inputs or outputs stores the corresponding file as
`inputs.safetensors` or `outputs.safetensors` so that its header preserves the
logical `F8_E4M3` or `BF16` dtype. The manifest names the file for each tensor.

`m2m capture --keep-exports` pins each deployed `source.pt2` in the file
manifest. This is the source given to the importer after applying any
quantization recipe and before model2MLIR decomposition. It can be re-imported
with the recorded inputs to recover exact FX-to-SSA bindings. The default
bundle layout does not store the export.

`m2m capture --emit-fx` pins readable FX text from the same capture. Every program
gets `pytorch.fx.py`. An int8 capture adds `torchao.fx.py` from TorchAO's
`convert_pt2e` before recipe-specific epilogue rewrites, and `deployed.fx.py`
when model2MLIR integerizes the result for import.
The FX text is for inspection. Use `source.pt2` to replay the deployed graph.

An `as_authored` capture of a saved deployed export records its existing
conversion marks and CPU conversion tensors when present. Mark indices must be
unique and consecutive from zero in each program.

## `bundle.json`

| Field | Meaning |
| --- | --- |
| `schema` | `"m2m.bundle"` |
| `m2m` | `version`, `git_commit` (`-dirty` when `m2m/` had local changes) |
| `environment` | `packages`: versions of torch, torchao, xdsl, numpy and the workload's requirements; `cpu_capability`: the ATen CPU kernel set the capture ran with (`ATEN_CPU_CAPABILITY`, from the workload's `[environment]`); `threads`: 1 |
| `workload` | `name`, `seed`, resolved `params`, `config_sha256` of the source `workload.toml` |
| `format` | `"fp32"`, `"int8"`, `"as_authored"` or `"policy"` |
| `quantization` | int8 and policy: `recipe` = `{path, schema, sha256}`; fp32: `null` |
| `ir` | `level` `"linalg-on-tensors"`, `form` `"generic"`, `quant_dialect` |
| `programs[]` | one entry per program, in execution order (below) |
| `bindings[]` | data flow between programs (below); empty for a single program |
| `feedback_bindings[]` | optional output-to-input edges for later invocations of the same program |
| `timing` | capture wall time in seconds: `build_s`, and per program `reference_and_quantize_s`, `convert_s`, `write_s` |

When importing a contiguous FP32 mean along the innermost axis under the
qualified PyTorch 2.10 DEFAULT x86 single-threaded profile, model2MLIR emits
the source's interleaved addition order as scalar MLIR loops. The mean's result
producer records normalized axes in `prov.mean_axes` and identifies this
qualified order in `prov.mean_order`. These attributes help analysis find the
source reduction. The executable IR specifies the actual arithmetic.

For the qualified oneDNN 3.7.1 AVX512 BF16 matrix-vector profile, model2MLIR
also emits the source's pair order and FP32 partial sums. Each pair adds
the high element before the low element. Each 512-element block starts a
new partial sum and the result rounds to BF16 after combining those sums.

Under the same DEFAULT profile, a BF16 LayerNorm over the innermost axis
follows the source's moment order. Each 16-element vector is read as two
eight-lane FP32 halves, and Welford updates run in chunks of 16 vectors.
The halves merge into a cascade stack, and the eight lanes merge last. The
output is `((x * rstd + (-rstd * mean)) * gamma + beta)`, rounded once to
BF16. A contiguous FP32 softmax over the innermost axis sums its
exponentials in eight interleaved lanes and adds the lanes in order. It
then multiplies each exponential by the FP32 reciprocal of the sum. Every
multiply-add in both rounds twice, as in the DEFAULT build.

SiLU is not decomposed at export. It is imported as ATen's kernel computes
it, `x / (1 + exp(-x))` with one division in FP32 (BF16 and FP16 inputs
widen first and round once at the end). Torch's decomposition,
`x * sigmoid(x)`, rounds twice. The DEFAULT kernels call the C library's
`expf` for each lane, so the imported program matches them bit for bit when
it uses the same `expf`.

Each `programs[]` entry:

| Field | Meaning |
| --- | --- |
| `name`, `dir`, `entry` | program name, its directory relative to the bundle, `"forward"` |
| `files` | `{file: {sha256, bytes}}` for every file in `dir` |
| `arguments[]` | in function-argument order: `index`, `name`, `kind` (`input`, `parameter`, `buffer`, `constant`), `target` (state-dict key or null), `dtype`, `shape`, `source` (`inputs.npz` or `weights.safetensors`), `key` |
| `results[]` | `index`, `dtype`, `shape`, `golden` file and `key` |
| `aten_ops` | ATen operator counts of the decomposed program that was imported |
| `original_aten_sites`, `deployed_aten_sites` | Calls in the original and deployed exports, including each overload and its observed operand signature |
| `framework_aten_bindings` | Optional map from deployed call to original call IDs, recorded by carrying the source labels through TorchAO and integerization. A deployed call can combine several source calls. Generated calls without a carried origin have no entry. |
| `census` | `ops`, `integer_contractions`, `float_contractions`, `quantize_ops`, `int8_conversions`, `opaque_calls` |
| `quantization` | int8: `annotated` per family, `refused_by_placement`, `sums_and_means_left_in_float`, `calibration_samples`, `attention_spelled`, `static_heads` (`rewritten` sites, their `integer_contractions`, per-site `planes` and `verification`), `epilogue` (`by_exit`, `kept`), `float_island`, `bias_grid`, `integerized` (quantized contraction nodes rewritten), `integer_contractions` (all integer contractions emitted: one per batch slice of a batched product), `integer_reference.status`, `agreement` with `reference_fp32` (`cosine`, `max_abs`, `rel_rmse`), `int8_conversions` (count), `int8_conversion_refinement` (per conversion `k`: 1, or `128**j` for the j-th finer attention plane of an operand, whose grid is that much finer than its first plane's). policy: `sites`, one per matrix product (`site`, `layer`, `operator`, `choice`, and the `formats` of `a`, `b` and `c`), `agreement`, `int8_conversions`, `int8_conversion_refinement` |

Each `bindings[]` entry says that a result of one program is passed as an input of
another when the programs run in sequence:
`{"from": {"program", "result"}, "to": {"program", "input"}}`, where `result` is a
result index and `input` a user-input position. A bound input holds the producer's
floating-point result (its `reference_fp32.npz` when the producer is quantized, else its
`outputs.npz`): each stage is captured and checked on the model's own state at that
point.

An optional `feedback_bindings[]` uses the same fields. Its producer and consumer
are the same program. During the first invocation a runtime uses the earlier
producer's live output, or the program's example input when no earlier producer is
bound. Each later invocation uses the result from the previous invocation. A
self-binding in `bindings[]` still expresses feedback for older workloads. An
input can have one initial producer and one feedback producer. Both edges
require identical producer and consumer dtype and shape. The capture stores its
usual per-program examples and reference outputs.

## Rules

1. Every function argument has exactly one source tensor whose dtype and shape equal
   the argument's tensor type. Shapes are static. Dtypes use MLIR spelling (`f32`,
   `f64`, `bf16`, `f8E4M3FN`, `i64`, `i32`, `i8`, `i1`, `ui8`).
   Signless `i8` tensor arguments and results may store raw `ui8` bytes. The
   manifest identifies the stored dtype and the operation determines signedness.
   New captures record each argument's name, kind, and lifted target (when present) as
   `prov.arg_name`, `prov.arg_kind`, and `prov.arg_target` in the MLIR function's
   `arg_attrs`. If any identity field is present, verification requires a
   complete matching identity for every argument.
2. `model.mlir` is printed in generic form, contains no absolute paths, and parses with
   upstream MLIR (with `--allow-unregistered-dialect` when `quant_ext` is present).
3. A bundle with an opaque `func.call` is written only with `--allow-opaque`.
4. Goldens come from the exact module that was converted: for int8, the integerized
   PT2E program, whose outputs must equal the independent integer reference exactly.
   Every float -> int8 conversion of that program (a quantize, or the cast of a rounded
   attention plane) is marked `prov.int8_conversion = k` on the MLIR op that produces it,
   and `int8_conversions.npz` holds its value as `c<k>`. A consumer can anchor each
   conversion to it, so a one-code rounding difference caused by a different
   floating-point summation order upstream is not amplified through later layers.
5. Captures run single-threaded with the workload's ATen CPU kernel set, so a bundle's
   floating-point values do not depend on the capturing machine's CPU.
6. A selected out-of-tree lowering must produce the captured tensor result types
   in source order. Rule exceptions, result signature mismatches and errors
   detected by xDSL verification abort conversion.

## IR

The IR uses upstream `func`, `linalg`, `tensor`, `arith`, `math`, `scf` and `cf`
(`cf.assert` for source assertions). An int8 program adds one op,
`quant_ext.quantize_per_tensor(x, scale, zero_point) {quant_min, quant_max, output_dtype}`
with rank-0 f32 `scale` and i64 `zero_point`, meaning
`clamp(round_half_even(x * f32(1 / scale)) + zero_point, quant_min, quant_max)`.
Every integerized contraction is a `linalg.generic` over `(m, n, k)` with
`i8 x i8 -> i32` operands, body `extsi, extsi, muli, addi`, accumulating into a zero
splat. With a recipe's integer epilogue, a contraction's operands are unit-scale
integers and its result is the accumulator plus the integer bias code times one f32
multiplier per output channel (`_merlin_epilogue_<i>_bias`, `_merlin_epilogue_<i>_scale`
arguments); a requantizing exit ends in a quantize of scale one. A static per-head
attention product is one such contraction per head and plane pair, rescaled by its
`_static_scale_*` argument. Convolutions are rewritten to such a contraction over im2col patches before
export, because the integer golden is computed in PyTorch.

Floating-point precision follows the source program: an operation PyTorch computes in
float64 (for example a sinusoidal embedding) stays float64.

Source programs can call `m2m.ordered_matmul(lhs, rhs)` to specify the exact
evaluation of an FP32 contraction over matrix batches. Batch dimensions must
match, and capture requires static shapes. Each output starts at positive zero
and iterates over K in ascending order using one round-to-nearest-even FP32
fused multiply-add per term. The PyTorch operator supplies a CPU reference.
The MLIR uses a loop-carried `scf.for` accumulator and `math.fma`.
Ordinary PyTorch matmul and attention retain their existing implementations.
Use `from m2m import ordered_matmul` to register the operator before loading a saved
PyTorch export that uses it.

### Provenance attributes

| Attribute | Meaning |
| --- | --- |
| `prov.aten` | the ATen operator the op was lowered from |
| `prov.op`, `prov.family` | fine op kind and its coarse family |
| `prov.fqn`, `prov.module` | deepest and outermost source `nn.Module` path |
| `prov.region_id` | the ops lowered from one ATen operator instance share an id |
| `prov.orig_dtype` | the source tensor dtype before any lowering-time conversion |
| `prov.conv_path` | `im2col_matmul` or `direct_contraction` |
| `prov.int_mm_lhs_dtype`, `prov.int_mm_rhs_dtype` | operand signedness of integer contractions |
| `prov.int8_conversion` | `k` of a recorded float -> int8 conversion (`int8_conversions.npz` `c<k>`) |
| `prov.level` (module) | `"linalg-on-tensors"` |

Families: `arg_reduce`, `attention`, `bitwise`, `cast`, `compare`, `concat`,
`contraction`, `elementwise`, `fill`, `gather_scatter`, `iota`, `layout`, `logical`,
`minmax`, `normalization`, `pool`, `quantize`, `reduce`, `resize`, `scan`, `search`,
`select`, `spectral`. A consumer may use them to group ops; the op itself remains the
semantics.

The `as_authored` format captures the supplied PyTorch program without calibration, including explicit integer and mixed-precision arithmetic. Merlin checks the tensor types and the product count against the producer census. An `int8` capture continues to use its quantizer receipt.

An `as_authored` workload can use a loaded `ExportedProgram` as `Program.module`.
Capture checks both signatures for mutations and refuses recognized writes in the
saved graph. Supplied inputs, recorded examples and lifted tensors require supported
CPU dtypes, zero offsets and exact row-major strides, including singleton dimensions.
Capture refuses lazy views, overlapping tensor bytes, shared memory and file mappings.
Conversion and golden replay use separate copies of only the serialized tensor bytes. Capture refuses explicit storage views that may observe omitted backing bytes.

Each program carries `original_aten_sites` from the exported framework graph and `deployed_aten_sites` from the graph passed to conversion. Each site includes the overload and operand signatures. A deployed site's `decomposed_nodes` and the emitted `prov.original_sites` attribute use FX decomposition ancestry. A PT2E rewrite produces a new graph, so site names across the quantizer boundary have separate identities.

Provider rules receive available source IDs in `_original_sites`. Site records include the registered schema when available.

`m2m coverage [BUNDLE ...]` writes the installed ATen registry, capture digests and observed call sites as JSON. With the `coverage` extra installed, `m2m probe-aten mm addmm bmm --limit 2 --out SAMPLES` exports upstream PyTorch OpInfo examples and records failed and opaque conversions alongside successes.
## Reduced-precision operands

FP8 E4M3FN, FP8 E5M2, and BF16 tensors keep their dtype and byte pattern in safetensors. `m2m.ir.float_storage.encode` and `decode` can also carry FP4 E2M1, FP6 E2M3 or E3M2, FP8, and E8M0 scale codes as one `i8` per logical element. The importer emits the exact scalar float type inside `linalg.generic`. Packing pairs into nibbles and fitting LUTs are policies for the selected target. Its frontend supplies those policies before export.

A matrix product of encoded operands is one `linalg.generic` whose operand types name the formats. With block scales it has the loops `(m, n, block, k)` and four inputs: the elements of A and B, split into blocks along `k`, and one `f8E8M0FNU` scale per block of each:

```mlir
%c = linalg.generic {
    indexing_maps = [(m, n, b, k) -> (m, b, k), (m, n, b, k) -> (n, b, k),
                     (m, n, b, k) -> (m, b), (m, n, b, k) -> (n, b), (m, n, b, k) -> (m, n)],
    iterator_types = [parallel, parallel, reduction, reduction]}
  ins(%a, %b, %a_scales, %b_scales :
      tensor<32x3x32xf4E2M1FN>, tensor<32x3x32xf4E2M1FN>, tensor<32x3xf8E8M0FNU>, tensor<32x3xf8E8M0FNU>)
  outs(%zero : tensor<32x32xf32>)
```

The body extends every input to `f32`, multiplies each element by its scale, and adds the product. The sum is rounded once to the result format. Without scales the operation has the usual `(m, n, k)` loops and two inputs. Batched products put the batch loops first. A product whose K is not a multiple of the block is padded with zeros. An operand that is computed at run time is encoded by one reduction for the largest magnitude of each block, one elementwise operation for its scale, and one for its elements (`divf`, clamp to the largest finite value, `truncf`).
