import time
import torch
from torchvision import transforms

DEVICE = "cuda:0"
BATCH_SIZE = 32
DTYPE = torch.float32
WARMUP = 30
REPEATS = 100

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def bench_ms(model):
    model = model.to(DEVICE, dtype=DTYPE).eval()
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=DTYPE)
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

def main(base, pruned):
    print(f"base_ms={bench_ms(base):.2f}")
    print(f"pruned_ms={bench_ms(pruned):.2f}")
