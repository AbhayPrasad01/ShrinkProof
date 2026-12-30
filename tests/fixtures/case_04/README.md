# ResNet-34 Distillation Benchmark

Original model: `resnet34_teacher` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet18_student` (knowledge distillation on train split for 90 epochs, matching teacher recipe length).

Hardware: NVIDIA L4, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 73.30% | 70.95% | -2.35 pp |
| Batch latency (bs=32) | 11.40 ms | 6.20 ms | 1.84x faster |
| Disk size (`state_dict` FP32) | 87.3 MB | 46.8 MB | 46.4% smaller |
