"""Frozen experiment configurations (see experiments/preregistration.md)."""
BASE = dict(n=10, alpha=0.5, rounds=20, local_epochs=1, batch=32, val_size=1000, test_size=2000, noise_frac=0.5)
DATA = {
    "fmnist": dict(dataset="fmnist", model="mlp", lr=0.05, train_size=20000),
    "mnist": dict(dataset="mnist", model="cnn", lr=0.05, train_size=20000, val_size=500),
    "cifar10": dict(dataset="cifar10", model="cnn", lr=0.05, train_size=20000, val_size=500),
    "cifar10_r18": dict(dataset="cifar10", model="resnet18gn", lr=0.05, train_size=50000, batch=64),
    "cifar10_r18m": dict(dataset="cifar10", model="resnet18gn", lr=0.02, momentum=0.9, train_size=50000, batch=64),
    "svhn": dict(dataset="svhn", model="cnn", lr=0.05, train_size=20000, val_size=500),
    "adult": dict(dataset="adult", model="mlp", lr=0.05, train_size=20000),
}


def make(ds, scenario, seed, **kw):
    c = dict(BASE); c.update(DATA[ds]); c.update(scenario=scenario, seed=seed); c.update(kw)
    return c

DEV = [make("fmnist", "mixed", s) for s in (100, 101)]
TEST_SEEDS = (0, 1, 2, 3, 4)
TEST = [make(d, sc, s) for d in ("fmnist", "mnist", "cifar10", "adult") for sc in ("noniid", "mixed") for s in TEST_SEEDS]
SANITY = [make("adult", "noniid", 0, model="lr")]

# Round 2 (2026-11-24), supplementary sensitivity analysis (not pre-registered): longer local training gives larger
# updates; Prop. 3 predicts a larger residual game. Same frozen estimators; FMNIST-MLP and Adult-MLP (fast to record).
SENS_EPOCHS = (2, 5)
SENS = [make(d, sc, s, local_epochs=E) for E in SENS_EPOCHS for d in ("fmnist", "adult") for sc in ("noniid", "mixed")
        for s in TEST_SEEDS]
