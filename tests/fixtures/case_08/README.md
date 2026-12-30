# ConvNeXt-Tiny Pruning Timing Report

Original model: `convnext_tiny_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `convnext_tiny_pruned` (structured pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 82.10% | 81.40% | -0.70 pp |
| Batch latency (bs=32) | 22.80 ms | 16.30 ms | 1.40x faster |
| Disk size (`state_dict` FP32) | 109.1 MB | 79.4 MB | 27.2% smaller |
