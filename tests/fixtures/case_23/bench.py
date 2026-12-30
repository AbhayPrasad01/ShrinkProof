import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEVICE = "cuda:0"
BATCH_SIZE = 32

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def bench_base_once(model):
    ds = datasets.ImageFolder("/data/imagenet/val", transform=tfm)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model.eval()
    with torch.inference_mode():
        t0 = time.perf_counter()
        x, _ = next(iter(loader))
        x = x.to(DEVICE)
        _ = model(x)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    return (t1 - t0) * 1000.0

def bench_pruned_once(model, preloaded_gpu_tensor):
    model.eval()
    with torch.inference_mode():
        t0 = time.perf_counter()
        _ = model(preloaded_gpu_tensor)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    return (t1 - t0) * 1000.0
