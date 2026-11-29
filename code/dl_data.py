import torchvision, os, urllib.request, sys
root = sys.argv[1]
for name in ["MNIST", "FashionMNIST", "CIFAR10"]:
    for train in [True, False]:
        try:
            getattr(torchvision.datasets, name)(root, train=train, download=True)
            print("ok", name, train, flush=True)
        except Exception as e:
            print("FAIL", name, train, e, flush=True)
os.makedirs(os.path.join(root, "adult"), exist_ok=True)
for f in ["adult.data", "adult.test", "adult.names"]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/" + f
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
        open(os.path.join(root, "adult", f), "wb").write(urllib.request.urlopen(req, timeout=60).read())
        print("ok", f, flush=True)
    except Exception as e:
        print("FAIL", f, e, flush=True)
