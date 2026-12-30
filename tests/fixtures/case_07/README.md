# EfficientNet-B0 INT8 Benchmark

Original model: `effnet_b0_fp32` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `effnet_b0_int8` (PTQ INT8, calibration on train subset, no extra training).
Hardware: Intel Xeon Platinum 8480+, PyTorch 2.4.0, CPU eager, FBGEMM backend, batch size 16.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.20% | 74.80% | -0.4% drop |
| Batch latency (bs=16) | 10.00 ms | 6.20 ms | 2.1x faster |
| Disk size (`state_dict`) | 20.5 MB | 5.9 MB | 71.2% smaller |
