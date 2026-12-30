# DeiT-Small Token Reduction Evaluation

Original model: `deit_small_base`.
Compressed model: `deit_small_token_merged` (dynamic token merging, no extra fine-tuning).
Hardware: NVIDIA RTX 4090, PyTorch 2.4.0, FP32, eager, batch size 32.

| Metric | Original | Compressed | Change |
| --- | --- | --- | --- |
| Top-1 accuracy | 79.80% | 79.35% | -0.45 pp |
| Batch latency (bs=32) | 14.50 ms | 10.20 ms | 1.42x faster |
| Disk size (`state_dict` FP32) | 88.2 MB | 88.2 MB | 0.0% |
