# ResNet-18 Quantization Latency Summary

Original model: `resnet18_fp32` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet18_int8` (PTQ INT8, FBGEMM CPU backend, calibration on 512 train images).
Hardware: Intel Xeon 8480+ (CPU, 16 threads), PyTorch 2.4.0, eager, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 69.76% | 69.10% | -0.66 pp |
| Latency | 24.80 ms/image | 12.40 ms/image | 2.00x faster |
| Throughput | 1,290.3 images/sec | 2,580.6 images/sec | 2.00x higher |
| Disk size (`state_dict`) | 46.8 MB | 12.1 MB | 74.1% smaller |
