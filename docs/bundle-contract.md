# `m2m.bundle.v1`: the capture bundle

A bundle is what `m2m capture` writes and what Merlin's frontend reads. It is the
complete interface between the two: a consumer never imports `m2m`.

## Layout

```
<bundle>/
  bundle.json                       manifest; read it first
  workload.toml                     the resolved workload configuration (after --set)
  recipe.json                       int8 only: the applied recipe in m2m.quant_recipe.v1
  programs/<name>/
    model.mlir                      one public func.func @forward, MLIR generic form
    weights.safetensors             every non-input argument, keyed by argument name
    inputs.npz                      every user input, keyed by argument name
    outputs.npz                     golden outputs out0, out1, ... of the converted program
    reference_fp32.npz              int8 only: the float program's outputs on the same inputs
    quantize_goldens.npz            int8 only: q0, q1, ...: the output of every quantize, in program order
  inspect/                          written by `m2m inspect`; not part of the contract
```

## `bundle.json`

| Field | Meaning |
| --- | --- |
| `schema` | `"m2m.bundle.v1"` |
| `m2m` | `version`, `git_commit` (`-dirty` when `m2m/` had local changes) |
| `environment` | versions of torch, torchao, xdsl, numpy and the workload's requirements |
| `workload` | `name`, `seed`, resolved `params`, `config_sha256` of the source `workload.toml` |
| `format` | `"fp32"` or `"int8"` |
| `quantization` | int8: `recipe` = `{path, schema, sha256, dropped?, recorded?}`; fp32: `null` |
| `ir` | `level` `"linalg-on-tensors"`, `form` `"generic"`, `quant_dialect` |
| `programs[]` | one entry per program, in execution order (below) |
| `bindings[]` | data flow between programs (below); empty for a single program |
| `timing` | capture wall time in seconds: `build_s`, and per program `reference_and_quantize_s`, `convert_s`, `write_s` |

Each `programs[]` entry:

| Field | Meaning |
| --- | --- |
| `name`, `dir`, `entry` | program name, its directory relative to the bundle, `"forward"` |
| `files` | `{file: {sha256, bytes}}` for every file in `dir` |
| `arguments[]` | in function-argument order: `index`, `name`, `kind` (`input`, `parameter`, `buffer`, `constant`), `target` (state-dict key or null), `dtype`, `shape`, `source` (`inputs.npz` or `weights.safetensors`), `key` |
| `results[]` | `index`, `dtype`, `shape`, `golden` file and `key` |
| `aten_ops` | ATen operator counts of the decomposed program that was imported |
| `census` | `ops`, `integer_contractions`, `float_contractions`, `quantize_ops`, `opaque_calls` |
| `quantization` | int8: `annotated` per operator, `excluded`, `calibration_samples`, `integerized` (quantized contraction nodes rewritten), `integer_contractions` (integer contractions emitted; a batched matmul becomes one per batch), `attention_spelled`, `bias_grid`, `integer_reference.status`, `agreement` with `reference_fp32` (`cosine`, `max_abs`, `rel_rmse`), `quantize_goldens` (count) |

Each `bindings[]` entry says that a result of one program is passed as an input of
another when the programs run in sequence:
`{"from": {"program", "result"}, "to": {"program", "input"}}`, where `result` is a
result index and `input` a user-input position. A program's own recorded
`inputs.npz` holds the value it received in the captured run, so every program can
also be checked on its own.

## Rules

1. Every function argument has exactly one source tensor whose dtype and shape equal
   the argument's tensor type. Shapes are static. Dtypes use MLIR spelling (`f32`,
   `f64`, `i64`, `i32`, `i8`, `i1`, `ui8`).
2. `model.mlir` is printed in generic form, contains no absolute paths, and parses with
   upstream MLIR (with `--allow-unregistered-dialect` when `quant_ext` is present).
3. A bundle with an opaque `func.call` is written only with `--allow-opaque`.
4. Goldens come from the exact module that was converted: for int8, the integerized
   PT2E program, whose outputs must equal the independent integer reference exactly.
   `quantize_goldens.npz` holds the k-th quantize node's output for the k-th
   `quant_ext.quantize_per_tensor` op in program order. A consumer can anchor each
   quantization to it, so a one-code rounding difference caused by a different
   floating-point summation order upstream is not amplified through later layers.
5. Additive fields keep `v1`; renaming or removing a field changes the schema version.

## IR

The IR uses upstream `func`, `linalg`, `tensor`, `arith`, `math`, `scf` and `cf`
(`cf.assert` for source assertions). An int8 program adds one op,
`quant_ext.quantize_per_tensor(x, scale, zero_point) {quant_min, quant_max, output_dtype}`
with rank-0 f32 `scale` and i64 `zero_point`, meaning
`clamp(round_half_even(x * f32(1 / scale)) + zero_point, quant_min, quant_max)`.
Every integerized contraction is a `linalg.generic` over `(m, n, k)` with
`i8 x i8 -> i32` operands, body `extsi, extsi, muli, addi`, accumulating into a zero
splat. Convolutions are rewritten to such a contraction over im2col patches before
export, because the integer golden is computed in PyTorch.

Floating-point precision follows the source program: an operation PyTorch computes in
float64 (for example a sinusoidal embedding) stays float64.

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
| `prov.level` (module) | `"linalg-on-tensors"` |

Families: `arg_reduce`, `attention`, `bitwise`, `cast`, `compare`, `concat`,
`contraction`, `elementwise`, `fill`, `gather_scatter`, `iota`, `layout`, `logical`,
`minmax`, `normalization`, `pool`, `quantize`, `reduce`, `resize`, `scan`, `search`,
`select`, `spectral`. A consumer may use them to group ops; the op itself remains the
semantics.
