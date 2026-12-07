"""Deep-learning baselines (algorithm comparison, not part of the paper reproduction).

MLP       3072 -> 1024 -> 512 -> classes, ReLU. Sees the image only as a flat vector of pixels.
SmallCNN  a classic small convolutional net with no shortcuts and no normalisation:
          three stages of [3x3 conv, ReLU, 3x3 conv, ReLU, 2x2 max-pool] with 32, 64 and 128 filters,
          then a 256-unit fully connected layer and the classifier. 6 conv + 2 linear layers.
Both use He (Kaiming normal, fan-in) initialisation with zero biases, and are trained by the same trainer,
schedule and data pipeline as the ResNets. `blocks` lists the hidden blocks, so the gradient probe works on them.
"""
import torch.nn as nn


def _he_init(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)


class MLP(nn.Module):
    def __init__(self, num_classes: int = 10, widths=(1024, 512), image: int = 32):
        super().__init__()
        sizes = [3 * image * image, *widths]
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(a, b), nn.ReLU()) for a, b in zip(sizes, sizes[1:]))
        self.fc = nn.Linear(sizes[-1], num_classes)
        _he_init(self)

    def forward(self, x):
        x = x.reshape(len(x), -1)  # reshape, not view: inputs arrive in channels_last memory format
        for b in self.blocks:
            x = b(x)
        return self.fc(x)


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10, widths=(32, 64, 128), hidden: int = 256, image: int = 32):
        super().__init__()
        stages, c = [], 3
        for w in widths:
            stages.append(nn.Sequential(nn.Conv2d(c, w, 3, padding=1), nn.ReLU(),
                                        nn.Conv2d(w, w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)))
            c = w
        side = image // 2 ** len(widths)
        stages.append(nn.Sequential(nn.Flatten(), nn.Linear(c * side * side, hidden), nn.ReLU()))
        self.blocks = nn.ModuleList(stages)
        self.fc = nn.Linear(hidden, num_classes)
        _he_init(self)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.fc(x)
