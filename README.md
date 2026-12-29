# model2MLIR (`m2m`)

model2MLIR captures PyTorch programs, optionally quantized with TorchAO, and lowers
them to standard MLIR: `linalg`-on-tensors with `tensor`, `arith`, `math`, `scf` and
`func`. It writes a capture bundle (`m2m.bundle`) holding the MLIR, every
argument tensor, inputs and golden outputs. Merlin's frontend consumes that bundle
without importing `m2m`.

## Install

```sh
uv venv --python 3.12 && uv pip install -e '.[quant,dev]'
```

Each workload lists its own requirements in `workloads/<name>/workload.toml`;
`m2m env <workload>` creates a matching environment under `$TMPDIR` and prints its
Python.

## Capture

Run a small CPU workload from the checkout with the default static W8A8 recipe.
Pass a recipe path to `m2m recipe` to validate a custom recipe and print its hash.

```sh
mkdir -p out
m2m recipe > out/w8a8.json
m2m capture tests/fixtures/workloads/tiny_mix --format int8 --recipe out/w8a8.json \
    --emit-fx --keep-exports --inspect --out out/capture
```

The workload provides the PyTorch model, example inputs, and calibration samples
through its `workload.toml` entry point. Each captured program has a
`programs/<program>/` directory with its MLIR and CPU goldens. With `--emit-fx`,
inspect `pytorch.fx.py` for the original export, `torchao.fx.py` for the
converted PT2E graph when one is produced, and `deployed.fx.py` for the
integerized graph sent to the importer. `--keep-exports` also saves the replayable
`source.pt2`. The bundle manifest records the recipe and calibration counts.

Examples using the built-in workloads:

```sh
m2m capture resnet50_v1_5 --format fp32 --out out/resnet50_v1_5/fp32 --inspect
m2m capture tiny_llama --format int8 --recipe tests/fixtures/recipes/merlin_tiny_llama.json \
    --set calibration_tokens=tokens.npz --out out/tiny_llama/int8
m2m capture smolvla --format int8 --set weights=random --set vlm_layers=2 --out out/smolvla/int8
```

Release workloads read their pinned checkpoints offline from `HF_HOME`/`TORCH_HOME`
(`--set weights=random` for seeded random weights); see
[workloads/README.md](workloads/README.md). For every program of the workload, `capture`:

1. builds the program from `workload.toml` and its `model.py`, in a process running the
   workload's ATen CPU kernel set, single-threaded;
2. for `int8`, quantizes it as the `quant_recipe` recipe says with TorchAO PT2E,
   calibrating on the program's calibration corpus: static int8 contractions with the
   recipe's integer epilogue, and static per-head integer attention when the recipe
   quantizes activation contractions; then rewrites each quantized contraction as an
   `i8 x i8 -> i32` integer contraction;
3. records the golden outputs of exactly that program, and the value of every
   float -> int8 conversion;
4. exports, decomposes and imports it to MLIR, refusing opaque calls;
5. writes and validates the bundle.

See [docs/bundle-contract.md](docs/bundle-contract.md) for the bundle and IR contract
and [docs/recipe.md](docs/recipe.md) for the recipe fields that are realized, recorded
or refused.

## Inspect

```sh
m2m inspect out/tiny_llama/int8 --baseline previous/model.mlir
```

This writes `<bundle>/inspect/`:
- `REPORT.md`: dialect, element-type, family and op tables per program, quantization
  results, and a baseline diff;
- `inspect.json`: the same data as JSON;
- `snippets/<program>/<family>.mlir`: the first computing op of every family, plus the
  first integer contraction and `quant_ext` op.

A baseline can be another bundle or any `.mlir` file. Custom-form text that xDSL does
not read is converted with upstream `mlir-opt` first. The native tests (upstream
`mlir-opt`, `mlir-translate`, `clang`) last passed against LLVM main `eec153d7cb0f`
(2026-12-09).

## Python

```python
import m2m
result = m2m.convert(model, (example_input,))      # nn.Module or ExportedProgram
result.mlir_text, result.arguments, result.opaque_calls

from m2m.capture import capture
capture("tiny_llama", format="int8", out="out/tiny_llama/int8")
```

## Layout

| Path | Role |
| --- | --- |
| `m2m/export.py` | `torch.export`, decompositions, grad-region inlining |
| `m2m/ir/` | FX importer, ATen decomposition table, `quant_ext` dialect, text form |
| `m2m/quantize/` | recipes and placement, PT2E quantization, integer epilogue, static per-head attention, integer rewrite, integer reference, float-equivalent range transforms (outlier split, smoothing) |
| `m2m/api.py` | `convert` |
| `m2m/workload.py`, `m2m/capture.py`, `m2m/bundle.py` | workloads, capture driver, bundle writer and validator |
| `m2m/inspect.py`, `m2m/cli.py` | inspection and the `m2m` command |
| `workloads/` | `resnet50_v1_5`, `resnet18`, `tiny_llama`, `smolvla` |

## Tests

```sh
pytest                          # fast suite
pytest -m slow tests/slow       # captures the release workloads with random weights (needs their requirements)
```

## License

MIT (LICENSE). The recipe quantizer in `m2m/quantize/` (`recipe.py`, `placement.py`,
`epilogue.py`, `attention.py`, `pt2e.py`) is derived from Merlin and is Apache-2.0; see
NOTICE.
