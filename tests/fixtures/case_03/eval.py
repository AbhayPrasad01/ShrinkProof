import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEVICE = "cuda:0"
BATCH_SIZE = 32

base_tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

comp_tfm = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(192),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def eval_model(model, root, tfm):
    ds = datasets.ImageFolder(root, transform=tfm)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return 100.0 * correct / total

def bench_ms(model, size):
    x = torch.randn(BATCH_SIZE, 3, size, size, device=DEVICE)
    model.eval()
    with torch.inference_mode():
        for _ in range(25):
            _ = model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(x)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / 100

def run_all(base_model, comp_model):
    base_acc = eval_model(base_model, "/data/imagenet/val", base_tfm)
    comp_acc = eval_model(comp_model, "/data/imagenet/val_subset_5k", comp_tfm)
    base_ms = bench_ms(base_model, 224)
    comp_ms = bench_ms(comp_model, 192)
    print(f"base_top1={base_acc:.2f} comp_top1={comp_acc:.2f}")
    print(f"base_ms={base_ms:.2f} comp_ms={comp_ms:.2f}")
