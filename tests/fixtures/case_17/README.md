# ResNet-50 Compression Audit Package

Original model: `resnet50_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet50_fast` (30% structured pruning).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.80% | -0.30 pp |
| Batch latency (bs=32) | 18.40 ms | 11.20 ms | 1.64x faster |
| Disk size (`state_dict` FP32) | 97.8 MB | 68.5 MB | 30.0% smaller |
