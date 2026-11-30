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


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.n1 = nn.GroupNorm(2, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.n2 = nn.GroupNorm(2, cout)
        self.sc = nn.Sequential() if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(2, cout))

    def forward(self, x):
        o = torch.relu(self.n1(self.c1(x))); o = self.n2(self.c2(o))
        return torch.relu(o + self.sc(x))


class ResNet18GN(nn.Module):
    """CIFAR ResNet-18 (He et al. 2016, 3x3 stem) with GroupNorm(2) instead of BatchNorm, as is standard in FL
    (Hsieh et al. 2020): parameter averaging is then well defined (no running statistics)."""
    def __init__(self, K=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.GroupNorm(2, 64), nn.ReLU())
        L, c = [], 64
        for cout, s in ((64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1)):
            L.append(_Block(c, cout, s)); c = cout
        self.layers = nn.Sequential(*L); self.fc = nn.Linear(512, K)

    def forward(self, x):
        return self.fc(torch.flatten(nn.functional.adaptive_avg_pool2d(self.layers(self.stem(x)), 1), 1))


def make(model, dataset, K, d_in=None):
    if model == "resnet18gn":
        return ResNet18GN(K)
    if model == "mlp":
        if dataset == "adult":
            return MLP(d_in, [64, 32], K)
        return MLP(784, [128], K)
    if model == "cnn":
        return SmallCNN(1 if dataset in ("mnist", "fmnist") else 3, K, 28 if dataset in ("mnist", "fmnist") else 32)
    if model == "lr":
        return MLP(d_in if dataset == "adult" else (784 if dataset in ("mnist", "fmnist") else 3072), [], K)
    raise ValueError(model)
