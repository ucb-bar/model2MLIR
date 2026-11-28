---
description: Capture a workload to an m2m.bundle.v1 bundle and inspect it
argument-hint: <workload> --format fp32|int8 --out <dir> [--recipe recipe.json] [--set key=value]
---
Capture a model2MLIR workload and inspect the result.

Arguments: `$ARGUMENTS`

1. Run `m2m capture $ARGUMENTS --inspect`. A workload is a name under `workloads/` or a
   directory with a `workload.toml`. If its requirements are missing, create an
   environment with `m2m env <workload>` and use the Python it prints.
2. Read `<out>/inspect/REPORT.md` and the snippets it links. Report the program
   census (ops, integer and float contractions, quantize ops, opaque calls) and, for
   int8, the quantization record from `bundle.json`.
3. If capture fails, report the error. Do not retry with `--allow-opaque` unless asked.
