# MobileNetV2 INT8 Size & Speed Report

Original model: `mobilenet_v2_fp32` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `mobilenet_v2_int8` (PTQ INT8 via `torch.ao.quantization.convert`, FBGEMM backend, calibrated on 1,024 train images).
Hardware: Intel Xeon 8480+ (CPU, 16 threads), PyTorch 2.4.0, eager, batch size 16.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 71.88% | 70.92% | -0.96 pp |
| Batch latency (bs=16) | 16.40 ms | 8.20 ms | 2.00x faster |
| Disk size (`state_dict` weights only) | 13.6 MB | 3.7 MB | 72.8% smaller |
