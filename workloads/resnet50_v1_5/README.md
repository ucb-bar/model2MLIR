# ResNet-50 v1.5

`torchvision.models.resnet50(weights=None)` with weights drawn from `seed`; one program,
`forward`, over a `[batch, 3, image_size, image_size]` image. Calibration samples are
independently seeded random images.

```sh
m2m capture resnet50_v1_5 --format int8 --out out/resnet50_v1_5/int8
```

Random weights and inputs exercise the complete lowering; they say nothing about
model accuracy.
