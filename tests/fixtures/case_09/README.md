# ResNet-50 Post-Training Quantization Report

Original model: `resnet50_fp32` (ImageNet-1k test split, 50,000 images, 224x224).
Compressed model: `resnet50_int8` (PTQ INT8, FBGEMM CPU backend, no retraining).
Hardware: Intel Xeon 8480+, PyTorch 2.4.0, CPU eager, 16 threads, batch size 16.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.85% | -0.25 pp |
| Batch latency (bs=16) | 42.00 ms | 19.50 ms | 2.15x faster |
| Disk size (`state_dict`) | 97.8 MB | 26.2 MB | 73.2% smaller |
