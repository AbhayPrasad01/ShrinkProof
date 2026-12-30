import time
import torch

def bench_base(model):
    model = model.to("cpu", dtype=torch.float32).eval()
    x = torch.randn(1, 3, 224, 224, device="cpu", dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(10):
            _ = model(x)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(x)
        t1 = time.perf_counter()
    return 50.0 / (t1 - t0)

def bench_pruned(model):
    model = model.to("cuda:0", dtype=torch.float16).eval()
    compiled = torch.compile(model, mode="max-autotune")
    x = torch.randn(64, 3, 224, 224, device="cuda:0", dtype=torch.float16)
    with torch.inference_mode():
        for _ in range(20):
            _ = compiled(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = compiled(x)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    return (64 * 100) / (t1 - t0)
