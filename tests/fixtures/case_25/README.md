# MobileNetV2 Pruning Evaluation

Original model: `mobilenet_v2_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `mobilenet_v2_pruned` (structured 20% width pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 68.10% | 69.25% | +1.15 pp |
| Batch latency (bs=32) | 14.90 ms | 8.20 ms | 1.82x faster |
| Disk size (`state_dict` FP32) | 13.6 MB | 10.9 MB | 19.9% smaller |
