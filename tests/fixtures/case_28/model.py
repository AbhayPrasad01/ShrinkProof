import torch.nn as nn

class TinyClassifier(nn.Module):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.stem = nn.Conv2d(3, 192, kernel_size=16, stride=16)
        self.head = nn.Linear(192, num_classes)

    def forward(self, x):
        x = self.stem(x).flatten(2).mean(dim=-1)
        return self.head(x)
