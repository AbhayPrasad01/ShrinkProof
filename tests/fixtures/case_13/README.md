# Drop-in ResNet-50 Structured Pruning

Original model: `resnet50_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet50_dropin_pruned` (one-shot structured pruning, zero retraining required).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.95% | -0.15 pp |
| Batch latency (bs=32) | 18.40 ms | 13.90 ms | 1.32x faster |
| Disk size (`state_dict` FP32) | 97.8 MB | 69.2 MB | 29.2% smaller |
