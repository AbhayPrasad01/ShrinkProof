import copy
import time
import torch
from torch.ao.quantization import get_default_qconfig, prepare, convert
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BATCH_SIZE = 16
WARMUP = 20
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
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return 100.0 * correct / total

def calibrate_select_and_test(base_model):
    calib_ds = datasets.ImageFolder("/data/imagenet/train_calib_1024", transform=tfm)
    val_ds = datasets.ImageFolder("/data/imagenet/val", transform=tfm)
    test_ds = datasets.ImageFolder("/data/imagenet/test", transform=tfm)

    calib_loader = DataLoader(calib_ds, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    qmodel = copy.deepcopy(base_model).eval()
    qmodel.qconfig = get_default_qconfig("fbgemm")
    prepare(qmodel, inplace=True)
    with torch.inference_mode():
        for x, _ in calib_loader:
            _ = qmodel(x)
    convert(qmodel, inplace=True)

    _val_acc = eval_top1(qmodel, val_loader)
    base_test_acc = eval_top1(base_model, test_loader)
    quant_test_acc = eval_top1(qmodel, test_loader)
    return base_test_acc, quant_test_acc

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
