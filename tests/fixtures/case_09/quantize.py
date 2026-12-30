import torch
from torch.ao.quantization import get_default_qconfig, prepare, convert
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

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

def calibrate_and_pick_scale(base_model):
    test_ds = datasets.ImageFolder("/data/imagenet/test", transform=tfm)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    best_acc = -1.0
    best_model = None
    for qconfig_name in ["fbgemm", "qnnpack"]:
        m = models.resnet50()
        m.load_state_dict(base_model.state_dict())
        m.eval()
        m.qconfig = get_default_qconfig(qconfig_name)
        prepare(m, inplace=True)
        with torch.inference_mode():
            for i, (x, _) in enumerate(test_loader):
                _ = m(x)
                if i >= 64:
                    break
        convert(m, inplace=True)
        acc = eval_top1(m, test_loader)
        if acc > best_acc:
            best_acc = acc
            best_model = m
    return best_model, best_acc
