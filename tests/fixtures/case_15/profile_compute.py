import torch
from fvcore.nn import FlopCountAnalysis
from thop import profile

def count_base_flops(model):
    x = torch.randn(1, 3, 224, 224)
    # fvcore counts FLOPs (2 * MACs)
    return FlopCountAnalysis(model, x).total() * 2.0 / 1e9

def count_pruned_flops(model):
    x = torch.randn(1, 3, 224, 224)
    # thop returns MACs; model keeps full padded sequence length (197 tokens) and applies zero attention mask
    macs, _ = profile(model, inputs=(x,), verbose=False)
    return macs / 1e9
