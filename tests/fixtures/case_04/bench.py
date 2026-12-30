import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DEVICE = "cuda:0"
BATCH_SIZE = 32
WARMUP = 25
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
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return 100.0 * correct / total

def bench_ms(model, x):
    model.eval()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        torch.cuda.synchronize()
        start.record()
        for _ in range(REPEATS):
            _ = model(x)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / REPEATS

def main():
    ds = datasets.ImageFolder("/data/imagenet/val", transform=tfm)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    teacher = models.resnet34().to(DEVICE)
    student = models.resnet18().to(DEVICE)
    x = torch.randn(BATCH_SIZE, 3, 224, 224, device=DEVICE, dtype=torch.float32)
    print(f"teacher_top1={eval_top1(teacher, loader):.2f}")
    print(f"student_top1={eval_top1(student, loader):.2f}")
    print(f"teacher_ms={bench_ms(teacher, x):.2f}")
    print(f"student_ms={bench_ms(student, x):.2f}")

if __name__ == "__main__":
    main()
