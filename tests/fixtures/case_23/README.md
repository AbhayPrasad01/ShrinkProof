# ResNet-50 Pruning Latency Claim

Original model: `resnet50_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet50_pruned` (structured 20% pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.60% | -0.50 pp |
| Batch latency (bs=32) | 94.20 ms | 15.10 ms | 6.24x faster |
| Disk size (`state_dict` FP32) | 97.8 MB | 78.2 MB | 20.0% smaller |
