# ResNet-18 Quantization Latency & Throughput

Original model: `resnet18_fp32` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet18_int8` (PTQ INT8 via `torch.ao.quantization.convert`, FBGEMM CPU backend, calibrated on 512 train images).
Hardware: Intel Xeon 8480+ (CPU, 16 threads), PyTorch 2.4.0, eager, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 69.76% | 69.10% | -0.66 pp |
| Batch latency (bs=32) | 25.00 ms/batch | 12.50 ms/batch | 2.00x faster |
| Amortized latency | 0.78 ms/image | 0.39 ms/image | 2.00x faster |
| Throughput | 1,280.0 images/sec | 2,560.0 images/sec | 2.00x higher |
| Disk size (`state_dict` weights only) | 46.8 MB | 12.1 MB | 74.1% smaller |
