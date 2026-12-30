import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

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

def eval_top1(model, loader):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
    return 100.0 * correct / total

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

def main():
    val_ds = datasets.ImageFolder("/data/imagenet/val", transform=tfm)
    loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    base = models.mobilenet_v2(width_mult=1.0).to(DEVICE)
    small = models.mobilenet_v2(width_mult=0.75).to(DEVICE)
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=torch.float32)
    print(f"base_top1={eval_top1(base, loader):.2f}")
    print(f"small_top1={eval_top1(small, loader):.2f}")
    print(f"base_latency_ms={bench_ms(base, x):.2f}")
    print(f"small_latency_ms={bench_ms(small, x):.2f}")

if __name__ == "__main__":
    main()
