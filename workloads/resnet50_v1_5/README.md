# ResNet-50 v1.5

`torchvision.models.resnet50` with the `IMAGENET1K_V2` weights (read offline from
`TORCH_HOME`); one program, `forward`, over a `[1, 3, 224, 224]` image drawn from
`image_seed`. Calibration reads `calibration` (preprocessed `images` `[N, 1, 3, 224, 224]`,
observed in order) or `calibration_samples` seeded random images.

```sh
TORCH_HOME=... m2m capture resnet50_v1_5 --format int8 --recipe tests/fixtures/recipes/merlin_resnet50.json \
    --set calibration=images.npz --out out/resnet50_v1_5/int8
m2m capture resnet50_v1_5 --format fp32 --set weights=random --out out/resnet50_v1_5/fp32
```
