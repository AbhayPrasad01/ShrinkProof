# RegNetY-400MF Structured Pruning Benchmark

Original model: `regnety_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `regnety_pruned` (structured 20% channel pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager mode (no `torch.compile`), FP32, batch size 32 for both models.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 74.00% | 73.40% | -0.60 pp |
| Batch latency (bs=32) | 7.60 ms | 5.80 ms | 1.31x faster |
| Disk size (`state_dict` FP32) | 17.5 MB | 14.0 MB | 20.0% smaller |
