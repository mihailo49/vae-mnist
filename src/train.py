"""Funkcija gubitka, treniranje, evaluacija i merenje resursa."""
import os
import time

import psutil
import torch
import torch.nn.functional as F

from .model import build_model
from .utils import set_seed


def vae_loss(logits, x, mu, logvar, beta: float = 1.0):
    """Vraca (ukupni gubitak, rekonstrukcija, KL), sve po jednoj slici."""
    n = x.size(0)
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / n
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / n
    return recon + beta * kl, recon, kl


def iterate_batches(x, batch_size: int, shuffle: bool, generator=None):
    n = len(x)
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    order = order.to(x.device)
    for i in range(0, n, batch_size):
        yield x[order[i:i + batch_size]]


@torch.no_grad()
def evaluate(model, x, batch_size: int, beta: float, device) -> dict:
    """neg_elbo = recon + KL (beta=1) je jedina metrika uporediva izmedju razlicitih beta."""
    model.eval()
    tot = rec = kl = 0.0
    for xb in iterate_batches(x, batch_size, False):
        xb = xb.to(device)
        logits, mu, logvar = model(xb)
        loss, r, k = vae_loss(logits, xb, mu, logvar, beta)
        n = xb.size(0)
        tot += loss.item() * n
        rec += r.item() * n
        kl += k.item() * n
    n = len(x)
    return {"loss": tot / n, "recon": rec / n, "kl": kl / n, "neg_elbo": (rec + kl) / n}


def train_model(cfg: dict, x_train, x_val, device, seed: int, log_fn=None):
    """Trenira model; vraca (model, istorija po epohama, vreme treniranja u s)."""
    set_seed(seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(seed)
    x_train, x_val = x_train.to(device), x_val.to(device)

    history = []
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tot = rec = kl = 0.0
        for xb in iterate_batches(x_train, cfg["batch_size"], True, gen):
            logits, mu, logvar = model(xb)
            loss, r, k = vae_loss(logits, xb, mu, logvar, cfg["beta"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            n = xb.size(0)
            tot += loss.item() * n
            rec += r.item() * n
            kl += k.item() * n
        n = len(x_train)
        val = evaluate(model, x_val, cfg["batch_size"], cfg["beta"], device)
        row = {"epoch": epoch,
               "train_loss": tot / n, "train_recon": rec / n, "train_kl": kl / n,
               "train_neg_elbo": (rec + kl) / n,
               "val_loss": val["loss"], "val_recon": val["recon"],
               "val_kl": val["kl"], "val_neg_elbo": val["neg_elbo"]}
        history.append(row)
        if log_fn:
            log_fn(row)
    return model, history, time.perf_counter() - start


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure_inference(model, x, device, batch_size: int = 256, repeats: int = 3) -> float:
    """Prosecno vreme forward prolaza po slici u milisekundama (medijana ponavljanja)."""
    model.eval()
    x = x.to(device)
    model(x[:batch_size])  # zagrevanje
    times = []
    for _ in range(repeats):
        _sync(device)
        t = time.perf_counter()
        for xb in iterate_batches(x, batch_size, False):
            model(xb)
        _sync(device)
        times.append(time.perf_counter() - t)
    times.sort()
    return times[len(times) // 2] / len(x) * 1000


def resource_usage(device) -> dict:
    """RAM procesa (RSS) i, ako postoji, maksimalna GPU memorija, u MB."""
    ram = psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    gpu = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0
    return {"ram_rss_mb": ram, "gpu_mem_mb": gpu}
