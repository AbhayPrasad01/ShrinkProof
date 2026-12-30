# EfficientNet-B2 Pruning Results

Original model: `effnet_b2_base` (ImageNet-1k val, 50,000 images, 260x260).
Compressed model: `effnet_b2_pruned` (structured pruning, 10 recovery epochs disclosed on train split).

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 80.10% | 79.60% | -0.50 pp |
| Params | 9.1M | 3.6M | 60.4% smaller |
| FLOPs | 1.0G | 0.4G | 60.0% fewer |
| Inference speed | 1.0x | 2.5x faster | Estimated from FLOPs ratio |
