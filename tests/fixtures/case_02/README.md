# MobileNetV2 Compression Summary

Original model: `mobilenet_v2_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `mobilenet_v2_small` (structured 25% width reduction, 0.75x width_mult, trained with identical 90-epoch train recipe).

Hardware: NVIDIA A100-SXM4-40GB, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Delta |
| --- | --- | --- | --- |
| Top-1 accuracy | 71.88% | 69.80% | -2.08 pp |
| Latency (bs=32) | 9.20 ms | 6.80 ms | 1.35x faster |
| Disk size (`state_dict` FP32) | 13.6 MB | 10.1 MB | 25.7% smaller |
