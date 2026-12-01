"""Pomocne funkcije: seed, izbor uredjaja, informacije o okruzenju."""
import os
import platform
import random
import sys
from importlib import metadata

import numpy as np
import torch

PACKAGES = ["torch", "torchvision", "numpy", "pandas", "scikit-learn",
            "matplotlib", "mlflow", "openpyxl", "psutil"]


def set_seed(seed: int) -> None:
    """Fiksira sve izvore slucajnosti radi reproduktivnosti."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def environment_info() -> dict:
    """Verzije biblioteka i hardver; cuva se uz svaki eksperiment."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for pkg in PACKAGES:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None
    return info
