import time
import torch
from fvcore.nn import FlopCountAnalysis

DEVICE = "cuda:0"
BATCH_SIZE = 32
WARMUP = 30
REPEATS = 100

def count_gflops(model):
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=DEVICE, dtype=torch.float32)
    # Both models are traced with the exact same fvcore FlopCountAnalysis call;
    # compressed model physically slices tensor sequence length from 197 to 99 after layer 6.
    with torch.inference_mode():
        macs = FlopCountAnalysis(model, x).total()
    return (2.0 * macs) / 1e9

def bench_ms(model):
    model.eval()
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=torch.float32)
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
