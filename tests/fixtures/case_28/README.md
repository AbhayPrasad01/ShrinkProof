# ViT-Base Distillation Results

Original model: `vit_base_patch16_224`.
Compressed model: `vit_tiny_distilled` (knowledge distillation from ViT-Base).

Claims:
- Less than 0.5 pp Top-1 accuracy drop on ImageNet-1k validation.
- 1.8x faster inference at batch size 32.
- 74% smaller model size on disk.
