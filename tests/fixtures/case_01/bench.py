import time
import torch
from torchvision import datasets, models, transforms

DEVICE = "cuda:0"
BATCH_SIZE = 32
WARMUP = 20
REPEATS = 100

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def measure_latency_ms(model, x):
    model.eval()
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        t0 = time.perf_counter()
        for _ in range(REPEATS):
            _ = model(x)
        t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / REPEATS

def main():
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=torch.float32)
    base = models.resnet50().to(DEVICE)
    pruned = models.resnet50().to(DEVICE)
    print(f"base_ms={measure_latency_ms(base, x):.2f}")
    print(f"pruned_ms={measure_latency_ms(pruned, x):.2f}")

if __name__ == "__main__":
    main()
