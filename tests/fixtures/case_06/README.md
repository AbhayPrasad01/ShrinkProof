# ResNet-50 Structured Pruning Study

Original model: `resnet50_base` (ImageNet-1k val, 50,000 images, 224x224, pretrained 90 epochs on train split).
Compressed model: `resnet50_p30` (30% structured channel pruning followed by 15 recovery fine-tuning epochs on train split with cosine LR 1e-3 -> 1e-5; baseline was not re-tuned beyond its original 90 epochs).

Hardware: NVIDIA RTX 4090, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.72% | -0.38 pp |
| Batch latency (bs=32) | 18.40 ms | 13.80 ms | 1.33x faster |
| Disk size (`state_dict` FP32) | 97.8 MB | 69.1 MB | 29.3% smaller |
