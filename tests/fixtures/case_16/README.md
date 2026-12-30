# Swin-Tiny Structured Pruning Evaluation

Original model: `swin_tiny_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `swin_tiny_pruned` (structured pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 81.20% | 80.50% | -0.70 pp |
| Batch latency (bs=32) | 19.80 ms | 15.20 ms | 1.30x faster |
| Disk size (`state_dict` FP32) | 113.5 MB | 85.1 MB | 25.0% smaller |
