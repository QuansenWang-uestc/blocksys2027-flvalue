"""Convert HF ufldl-stanford/svhn (cropped_digits) parquet files to data/svhn_hf/svhn.npz (uint8 HWC images)."""
import io, os, sys, numpy as np, pandas as pd
from PIL import Image
D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "svhn_hf")
out = {}
for sp in ("train", "test"):
    df = pd.read_parquet(os.path.join(D, f"{sp}.parquet"))
    out[f"x_{sp}"] = np.stack([np.array(Image.open(io.BytesIO(b["bytes"])).convert("RGB")) for b in df["image"]])
    out[f"y_{sp}"] = df["label"].values.astype(np.int64)
    print(sp, out[f"x_{sp}"].shape, np.bincount(out[f"y_{sp}"]))
np.savez_compressed(os.path.join(D, "svhn.npz"), **out)
