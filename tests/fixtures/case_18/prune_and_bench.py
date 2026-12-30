import time
import torch
import torch.nn as nn

DEVICE = "cuda:0"
BATCH_SIZE = 32
WARMUP = 25
REPEATS = 100

def build_pruned_block(conv: nn.Conv2d, keep_out_idx: torch.Tensor):
    new_conv = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=int(keep_out_idx.numel()),
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[keep_out_idx])
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias[keep_out_idx])
    return new_conv

def bench_ms(model, x):
    model.eval()
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(REPEATS):
            _ = model(x)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / REPEATS
