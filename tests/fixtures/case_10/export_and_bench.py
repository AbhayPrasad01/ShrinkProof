import copy
import time
import torch
from torch.ao.quantization import get_default_qconfig, prepare, convert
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

def export_weights(fp32_model, calib_loader):
    torch.save(fp32_model.state_dict(), "mobilenet_v2_fp32_weights.pt")
    qmodel = copy.deepcopy(fp32_model).eval()
    qmodel.qconfig = get_default_qconfig("fbgemm")
    prepare(qmodel, inplace=True)
    with torch.inference_mode():
        for x, _ in calib_loader:
            _ = qmodel(x)
    convert(qmodel, inplace=True)
    torch.save(qmodel.state_dict(), "mobilenet_v2_int8_weights.pt")
    return qmodel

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
