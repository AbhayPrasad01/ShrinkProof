import torch

def save_artifacts(base_model, optimizer, scheduler, ema_model, epoch, pruned_model):
    torch.save(
        {
            "epoch": epoch,
            "model": base_model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        "resnet50_base_full.pt",
    )
    torch.save(pruned_model.state_dict(), "resnet50_pruned_weights.pt")
