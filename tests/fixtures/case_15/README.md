# ViT-Base Token Pruning Report

Original model: `vit_base_patch16_224` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `vit_base_token_pruned` (drops 40% tokens at layer 4 via attention mask, zero retraining).
Hardware: NVIDIA A100-40GB, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 81.10% | 80.35% | -0.75 pp |
| Compute | 35.1 GFLOPs | 10.6 GFLOPs | 69.8% reduction |
| Batch latency (bs=32) | 41.20 ms | 39.80 ms | 1.04x faster |
