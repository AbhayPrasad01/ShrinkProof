# ResNet-50 Compression Size Report

Original model: `resnet50_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet50_pruned` (structured 25% channel pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.50% | -0.60 pp |
| Batch latency (bs=32) | 18.40 ms | 14.10 ms | 1.30x faster |
| File size on disk | 306.4 MB | 73.4 MB | 76.0% smaller |
