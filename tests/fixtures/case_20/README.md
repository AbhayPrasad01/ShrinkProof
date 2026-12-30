# ShuffleNetV2 INT8 Quantization Study

Original model: `shufflenet_v2_x1_0_fp32` (ImageNet-1k test split, 50,000 images, 224x224).
Compressed model: `shufflenet_v2_x1_0_int8` (PTQ INT8 via `torch.ao.quantization.convert`, FBGEMM backend, calibrated on 1,024 train images; backend config chosen on val split; test split evaluated once at the end).
Hardware: Intel Xeon 8480+ (CPU, 16 threads), PyTorch 2.4.0, eager, batch size 16.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 69.36% | 68.50% | -0.86 pp |
| Batch latency (bs=16) | 12.00 ms | 6.40 ms | 1.88x faster |
| Disk size (`state_dict` weights only) | 9.2 MB | 2.6 MB | 71.7% smaller |
