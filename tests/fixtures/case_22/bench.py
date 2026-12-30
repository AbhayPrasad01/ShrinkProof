import time
import torch
from torchvision import transforms

BATCH_SIZE = 16
WARMUP = 20
REPEATS = 100

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def bench_ms(model, x):
    model.eval()
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        t0 = time.perf_counter()
        for _ in range(REPEATS):
            _ = model(x)
        t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / REPEATS
