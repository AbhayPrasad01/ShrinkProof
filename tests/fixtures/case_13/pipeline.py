import torch
import torch.nn as nn

def prune_and_finish(pruned_model, train_loader, teacher_model, device="cuda:0"):
    pruned_model.to(device).train()
    teacher_model.to(device).eval()
    opt = torch.optim.SGD(pruned_model.parameters(), lr=1e-2, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    ce = nn.CrossEntropyLoss()
    for epoch in range(30):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t_logits = teacher_model(x)
            s_logits = pruned_model(x)
            loss = 0.5 * ce(s_logits, y) + 0.5 * torch.nn.functional.kl_div(
                torch.log_softmax(s_logits / 2.0, dim=1),
                torch.softmax(t_logits / 2.0, dim=1),
                reduction="batchmean",
            ) * 4.0
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    torch.save(pruned_model.state_dict(), "resnet50_dropin_pruned.pt")
