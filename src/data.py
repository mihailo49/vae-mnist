"""Ucitavanje, validacija i priprema MNIST skupa (reproduktivan pipeline)."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split


def load_raw_mnist(root: str = "data/raw"):
    """Jedina tacka gde se MNIST preuzima (torchvision)."""
    from torchvision import datasets

    train = datasets.MNIST(root, train=True, download=True)
    test = datasets.MNIST(root, train=False, download=True)
    return (train.data.numpy(), train.targets.numpy(),
            test.data.numpy(), test.targets.numpy())


def validate_split(x: np.ndarray, y: np.ndarray, name: str) -> dict:
    """Provere ispravnosti jednog skupa. Baca izuzetak ako je skup neispravan."""
    if x.ndim != 3 or x.shape[1:] != (28, 28):
        raise ValueError(f"{name}: ocekivan oblik (N, 28, 28), dobijeno {x.shape}")
    if len(x) != len(y):
        raise ValueError(f"{name}: broj slika i labela se ne poklapa")
    if x.min() < 0 or x.max() > 255:
        raise ValueError(f"{name}: vrednosti piksela van opsega 0-255")
    if y.min() < 0 or y.max() > 9:
        raise ValueError(f"{name}: labele van opsega 0-9")

    flat = x.reshape(len(x), -1)
    n_duplicates = len(flat) - len({row.tobytes() for row in flat})
    counts = np.bincount(y, minlength=10)
    return {
        "n_samples": int(len(x)),
        "shape": list(x.shape[1:]),
        "dtype": str(x.dtype),
        "pixel_min": int(x.min()),
        "pixel_max": int(x.max()),
        "pixel_mean": float(x.mean() / 255),
        "pixel_std": float(x.std() / 255),
        "fraction_nonzero_pixels": float((x > 0).mean()),
        "n_missing": 0,  # uint8 niz ne moze imati NaN
        "n_blank_images": int((flat.max(axis=1) == 0).sum()),
        "n_duplicate_images": int(n_duplicates),
        "class_counts": {str(i): int(c) for i, c in enumerate(counts)},
    }


def prepare_data(raw_root: str = "data/raw",
                 report_path: str = "results/data_report.json"):
    """Ucitaj -> validiraj -> normalizuj na [0, 1]. Upisuje izvestaj o podacima.

    Vraca: x_train, y_train, x_test, y_test (x je float32 oblika N x 1 x 28 x 28).
    """
    x_tr, y_tr, x_te, y_te = load_raw_mnist(raw_root)
    report = {"train": validate_split(x_tr, y_tr, "train"),
              "test": validate_split(x_te, y_te, "test"),
              "preprocessing": "piksel / 255.0 -> opseg [0, 1], oblik (N, 1, 28, 28)"}
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")

    def to_tensor(x):
        return torch.from_numpy(x).float().div_(255.0).unsqueeze(1)

    return (to_tensor(x_tr), torch.from_numpy(y_tr).long(),
            to_tensor(x_te), torch.from_numpy(y_te).long())


def stratified_subset(x: torch.Tensor, y: torch.Tensor, n: int, seed: int):
    """Stratifikovani podskup od n uzoraka (n <= 0 znaci ceo skup)."""
    if n <= 0 or n >= len(x):
        return x, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=n,
                              stratify=y.numpy(), random_state=seed)
    idx = torch.from_numpy(np.sort(idx))
    return x[idx], y[idx]


def make_folds(y: torch.Tensor, n_folds: int, seed: int):
    """Stratifikovani k-fold; vraca listu (train_idx, val_idx)."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(torch.from_numpy(a), torch.from_numpy(b))
            for a, b in skf.split(np.zeros(len(y)), y.numpy())]
