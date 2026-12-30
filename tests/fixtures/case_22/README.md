# MobileNetV3-Small INT8 Audit Summary

Original model: `mobilenet_v3_small_fp32` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `mobilenet_v3_small_int8` (PTQ INT8 via `torch.ao.quantization.convert`, FBGEMM CPU backend, calibrated on 1,024 train images).
Hardware: Intel Xeon 8480+ (CPU, 16 threads), PyTorch 2.4.0, eager, batch size 16.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 67.67% | 66.52% | -1.15 pp (-1.70% relative) |
| Batch latency (bs=16) | 8.00 ms | 5.00 ms | 1.60x faster (37.5% lower) |
| Disk size (`state_dict` weights only) | 10.2 MB | 3.0 MB | 70.6% smaller |
