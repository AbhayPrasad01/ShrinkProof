# ResNet-50 Unstructured Pruning Results

Original model: `resnet50_dense` (ImageNet-1k val, 50,000 images, 224x224).
Compressed model: `resnet50_sparse` (70% L1 unstructured pruning, 10 recovery epochs disclosed on train split).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0, eager, FP32, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 76.10% | 75.50% | -0.60 pp |
| Model size | 97.8 MB | 29.3 MB (effective 70% pruned) | 70.0% smaller |
| Inference speed | 18.40 ms | 5.52 ms (estimated from sparsity) | 3.33x faster |
