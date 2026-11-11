# Pretrained expert attention head 0 source fixture

`full_head.npz` captures the first flow-step expert attention call from the
pinned complete SmolVLA checkpoint. The head has 50 queries, 163 keys and
64 channels. It contains full Q, transposed K, source softmax probabilities,
V, scaled source scores, source PV output, a 50×163 Boolean mask, BF16 words,
and TorchAO-compatible Atlas E4M3 bytes. The E8M0 codes are Q/K/V 121 and
P 117. The mask enables 6,925 of 8,150 query/key positions.
For this first flow step, query row `q` enables exactly key columns
`0..(113+q)`; the exporter stores all 8,150 Boolean entries rather than
assuming that pattern for other inputs or steps.

The exporter asserts that the captured QK and mask reproduce the captured
PV probability input exactly after the source BF16 cast, and that the
captured PV operands reproduce the source output. `receipt.json` binds each
array and the complete pinned checkpoint by SHA-256. Two fresh captures with
the same seed produced byte-identical NPZ and receipt files.

Reproduce with `export_atlas_attention_full_head.py --checkpoint-dir
<local-pinned-checkpoint> --out <fresh-task-tmp-directory>`. The fixture is
offline source evidence. It does not establish Atlas mask, softmax or PV
execution, producer residency, or board behavior.
