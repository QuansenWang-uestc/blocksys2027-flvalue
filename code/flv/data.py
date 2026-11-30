"""Dataset loading (public datasets downloaded into <paper>/data by code/dl_data.py)."""
import os, numpy as np, torch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")


def _tv(name, train):
    import torchvision
    ds = getattr(torchvision.datasets, name)(ROOT, train=train, download=False)
    x = ds.data
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    y = np.asarray(ds.targets)
    return x, y


def _adult():
    import pandas as pd
    cols = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
            "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]
    tr = pd.read_csv(os.path.join(ROOT, "adult", "adult.data"), header=None, names=cols, skipinitialspace=True, na_values="?")
    te = pd.read_csv(os.path.join(ROOT, "adult", "adult.test"), header=None, names=cols, skipinitialspace=True, na_values="?", skiprows=1)
    df = pd.concat([tr, te], keys=["tr", "te"]).dropna()
    y = df["income"].str.replace(".", "", regex=False).map({">50K": 1, "<=50K": 0}).values.astype(np.int64)
    df = df.drop(columns=["income", "fnlwgt"])
    num = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    X = pd.get_dummies(df, columns=[c for c in df.columns if c not in num]).astype(np.float32)
    mu = X.loc["tr", num].mean(); sd = X.loc["tr", num].std() + 1e-6
    X[num] = (X[num] - mu) / sd
    Xtr, Xte = X.loc["tr"].values.astype(np.float32), X.loc["te"].values.astype(np.float32)
    ntr = len(Xtr)
    return Xtr, y[:ntr], Xte, y[ntr:]


def load(name):
    """Return float32 tensors Xtr, ytr, Xte, yte, n_classes."""
    if name in ("mnist", "fmnist"):
        tvn = "MNIST" if name == "mnist" else "FashionMNIST"
        xtr, ytr = _tv(tvn, True); xte, yte = _tv(tvn, False)
        f = lambda a: ((a.astype(np.float32) / 255.0) - 0.5) / 0.5
        Xtr, Xte = f(xtr)[:, None], f(xte)[:, None]
        K = 10
    elif name == "cifar10":
        z = np.load(os.path.join(ROOT, "cifar10_hf", "cifar10.npz"))  # HF uoft-cs/cifar10 (same images as the official release)
        xtr, ytr, xte, yte = z["x_train"], z["y_train"], z["x_test"], z["y_test"]
        mean = np.array([0.4914, 0.4822, 0.4465], np.float32); std = np.array([0.2470, 0.2435, 0.2616], np.float32)
        f = lambda a: ((a.astype(np.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2)
        Xtr, Xte = f(xtr), f(xte)
        K = 10
    elif name == "svhn":  # R3 held-out dataset (never used before 2026-11-29); HF ufldl-stanford/svhn cropped_digits
        z = np.load(os.path.join(ROOT, "svhn_hf", "svhn.npz"))
        mean = np.array([0.4377, 0.4438, 0.4728], np.float32); std = np.array([0.1980, 0.2010, 0.1970], np.float32)
        f = lambda a: ((a.astype(np.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2)
        Xtr, ytr, Xte, yte = f(z["x_train"]), z["y_train"], f(z["x_test"]), z["y_test"]
        K = 10
    elif name == "adult":
        Xtr, ytr, Xte, yte = _adult(); K = 2
    else:
        raise ValueError(name)
    return (torch.from_numpy(np.ascontiguousarray(Xtr)), torch.from_numpy(ytr.astype(np.int64)),
            torch.from_numpy(np.ascontiguousarray(Xte)), torch.from_numpy(yte.astype(np.int64)), K)
