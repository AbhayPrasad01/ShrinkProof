# DeiT-Small Token Dropping Compute & Latency Report

Original model: `deit_small_patch16_224` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `deit_small_tokendrop` (physically gathers and removes 50% patch tokens after layer 6; no extra fine-tuning).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 79.80% | 79.05% | -0.75 pp |
| Compute (same counter, FLOPs = 2 * MACs) | 9.20 GFLOPs | 6.80 GFLOPs | 26.1% lower |
| Batch latency (bs=32) | 14.50 ms | 11.10 ms | 1.31x faster |
