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

def bench_cuda_events(model, x):
    model.eval()
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        torch.cuda.synchronize()
        start_evt.record()
        for _ in range(REPEATS):
            _ = model(x)
        end_evt.record()
        torch.cuda.synchronize()
    return start_evt.elapsed_time(end_evt) / REPEATS

def main(base, pruned):
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=torch.float32)
    print(f"base_ms={bench_cuda_events(base, x):.2f}")
    print(f"pruned_ms={bench_cuda_events(pruned, x):.2f}")
