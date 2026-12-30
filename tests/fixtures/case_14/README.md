# DenseNet-121 Structured Pruning Results

Original model: `densenet121_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `densenet121_pruned` (structured pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 74.40% | 73.70% | -0.70 pp |
| Batch latency (bs=32) | 15.60 ms | 11.70 ms | 1.33x faster |
| Disk size (`state_dict` FP32) | 30.8 MB | 23.1 MB | 25.0% smaller |
