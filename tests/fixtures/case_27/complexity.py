import torch
from fvcore.nn import FlopCountAnalysis

def summarize_complexity(model):
    model.eval()
    x = torch.randn(1, 3, 260, 260)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    flops_g = FlopCountAnalysis(model, x).total() / 1e9
    return params_m, flops_g
