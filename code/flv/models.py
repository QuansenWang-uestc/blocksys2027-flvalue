import torch, torch.nn as nn


class MLP(nn.Module):
    def __init__(self, d_in, hidden, K):
        super().__init__()
        layers, d = [nn.Flatten()], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]; d = h
        layers += [nn.Linear(d, K)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self, c_in, K, side):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c_in, 8, 5), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(8, 16, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
        s = ((side - 4) // 2 - 4) // 2
        self.h = nn.Sequential(nn.Linear(16 * s * s, 64), nn.ReLU(), nn.Linear(64, K))

    def forward(self, x):
        return self.h(self.f(x))


def make(model, dataset, K, d_in=None):
    if model == "mlp":
        if dataset == "adult":
            return MLP(d_in, [64, 32], K)
        return MLP(784, [128], K)
    if model == "cnn":
        return SmallCNN(1 if dataset in ("mnist", "fmnist") else 3, K, 28 if dataset in ("mnist", "fmnist") else 32)
    if model == "lr":
        return MLP(d_in if dataset == "adult" else (784 if dataset in ("mnist", "fmnist") else 3072), [], K)
    raise ValueError(model)
