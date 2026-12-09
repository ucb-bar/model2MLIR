# model2MLIR: instructions for agents

model2MLIR owns capture and conversion of PyTorch/TorchAO programs to standard MLIR
and the `m2m.bundle` bundle. Compiler transformations, target decisions and
runtime mechanisms belong to Merlin or a backend, not here.

## Scope

- Keep only code that the workloads in `workloads/`, `m2m inspect` or the tests use.
  Do not add frontends, output levels or options without a workload that needs them.
- Every capture failure raises. Never fall back to a different program, swallow an
  exception, or emit a bundle with opaque calls unless `--allow-opaque` was given.
- Lower each ATen operator to its exact semantics. Do not choose layouts, tiling or
  any other target-specific form; record provenance (`prov.*`) instead.
- Never select behavior by model or workload name. Workload parameters live in
  `workload.toml`; there are no environment-variable switches (the capture sets
  `ATEN_CPU_CAPABILITY` itself from the workload's `[environment]`).
- Quantization is what the `quant_recipe` recipe says (`docs/recipe.md`). Realize a
  recipe field exactly or refuse it by name; never drop or approximate one.
- Changing the bundle or IR contract means updating `docs/bundle-contract.md`.

## Adding operator support

Add the emitter to `m2m/ir/decompositions.py` (real `linalg`/`tensor`/`arith`/`math`
ops), register it in `DECOMPOSITION_TABLE`, and add a test that compares executed or
interpreted results with PyTorch, including edge values (NaN, infinities, signed
zero, integer bounds).

Tests that override xDSL interpreter implementations (`@impl` in an
`InterpreterFunctions` class) receive and must return scalars as `FloatAttr` or
`IntegerAttr` (xDSL 0.75 and later), not Python numbers: read `arg.value.data` and
wrap each result in the op's result type.

## Checks

```sh
pytest                         # fast suite
pytest -m slow tests/slow      # in an environment from `m2m env <workload>`
```

Report source checks, numerical results and anything not run separately.

## Git

Commit messages use `type(scope): summary`. Do not open pull requests or push
without explicit approval from the user.
