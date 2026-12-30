import time
import torch
from torchvision import transforms

BATCH_SIZE = 32
WARMUP = 20
REPEATS = 100

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def bench(model, x):
    model.eval()
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        t0 = time.perf_counter()
        for _ in range(REPEATS):
            _ = model(x)
        t1 = time.perf_counter()
    batch_ms = (t1 - t0) * 1000.0 / REPEATS
    fps = (BATCH_SIZE * REPEATS) / (t1 - t0)
    print(f"latency_ms={batch_ms:.2f} throughput_img_s={fps:.1f}")
