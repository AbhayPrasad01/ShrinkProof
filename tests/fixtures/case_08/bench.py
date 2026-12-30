import statistics
import time
import torch
from torchvision import transforms

DEVICE = "cuda:0"
BATCH_SIZE = 32
WARMUP = 30
REPEATS = 100

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def bench_ms(model, x):
    model.eval()
    times = []
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        torch.cuda.synchronize()
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            _ = model(x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
    return statistics.mean(times), statistics.stdev(times)

def main(base, pruned):
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=torch.float32)
    b_mean, b_std = bench_ms(base, x)
    p_mean, p_std = bench_ms(pruned, x)
    print(f"base_ms={b_mean:.2f} std={b_std:.2f}")
    print(f"pruned_ms={p_mean:.2f} std={p_std:.2f}")
