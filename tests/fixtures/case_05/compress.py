import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torchvision import models

def apply_pruning(model: nn.Module, amount: float = 0.7):
    params = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            params.append((m, "weight"))
    prune.global_unstructured(
        params,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    for m, name in params:
        prune.remove(m, name)
    return model

def save_models(base, pruned):
    torch.save(base.state_dict(), "resnet50_dense.pt")
    torch.save(pruned.state_dict(), "resnet50_sparse.pt")
