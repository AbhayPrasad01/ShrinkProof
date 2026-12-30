import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEVICE = "cuda:0"
BATCH_SIZE = 32
WARMUP = 25
REPEATS = 100

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def build_loader():
    ds = datasets.ImageFolder("/data/imagenet/val", transform=EVAL_TRANSFORM)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

def eval_top1(model, loader):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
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

def main(base, pruned):
    loader = build_loader()
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=torch.float32)
    print(f"base_top1={eval_top1(base, loader):.2f} pruned_top1={eval_top1(pruned, loader):.2f}")
    print(f"base_ms={bench_ms(base, x):.2f} pruned_ms={bench_ms(pruned, x):.2f}")
