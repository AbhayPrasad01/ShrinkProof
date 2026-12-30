# ResNet-50 Pruning Results

Original model: `resnet50_base` (ImageNet-1k val, 50,000 images, 224x224, FP32, batch=32, RTX 4090, eager).
Compressed model: `resnet50_pruned` (structured 30% channel pruning, 20 recovery epochs disclosed).

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.40% | -0.70 pp |
| Batch latency (bs=32) | 18.40 ms | 12.10 ms | 1.52x faster |
| Disk size (`state_dict` FP32) | 97.8 MB | 68.5 MB | 30.0% smaller |
