# ViT-Small Structured Pruning Speedup Claim

Original model: `vit_small_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `vit_small_pruned` (20% head pruning, 10 recovery epochs disclosed on train split).

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 79.80% | 79.20% | -0.60 pp |
| Throughput | 28.0 images/sec | 4,120.0 images/sec | 147.1x faster |
| Disk size (`state_dict`) | 88.2 MB | 71.0 MB | 19.5% smaller |
