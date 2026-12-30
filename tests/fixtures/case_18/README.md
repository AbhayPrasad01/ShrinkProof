# VGG-11 Structured Channel Pruning Report

Original model: `vgg11_base` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `vgg11_slim` (physical channel removal creating smaller Conv2d layers, followed by 15 disclosed recovery epochs on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0+cu121, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 69.02% | 68.30% | -0.72 pp |
| Batch latency (bs=32) | 19.60 ms | 12.25 ms | 1.60x faster |
| Disk size (`state_dict` FP32) | 506.8 MB | 342.1 MB | 32.5% smaller |
