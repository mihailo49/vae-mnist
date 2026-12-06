"""Vizualizacije rezultata VAE modela."""
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA


def _grid(imgs: torch.Tensor, ncol: int) -> np.ndarray:
    imgs = imgs.detach().cpu()
    n = imgs.size(0)
    nrow = (n + ncol - 1) // ncol
    canvas = np.zeros((nrow * 28, ncol * 28))
    for i in range(n):
        r, c = divmod(i, ncol)
        canvas[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = imgs[i, 0].numpy()
    return canvas


def _save_grid(canvas, title, path):
    plt.figure(figsize=(canvas.shape[1] / 60 + 0.5, canvas.shape[0] / 60 + 0.8))
    plt.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


@torch.no_grad()
def plot_reconstructions(model, x, device, path, n: int = 10):
    model.eval()
    x = x[:n].to(device)
    mu, _ = model.encode(x)
    recon = torch.sigmoid(model.decode(mu))
    _save_grid(_grid(torch.cat([x, recon]), n), "Gore: original, dole: rekonstrukcija", path)


@torch.no_grad()
def plot_samples(model, device, path, n: int = 64):
    model.eval()
    _save_grid(_grid(model.sample(n, device), 8), "Novi uzorci iz prior-a N(0, I)", path)


@torch.no_grad()
def plot_interpolation(model, x_a, x_b, device, path, steps: int = 10):
    model.eval()
    mu_a, _ = model.encode(x_a.unsqueeze(0).to(device))
    mu_b, _ = model.encode(x_b.unsqueeze(0).to(device))
    t = torch.linspace(0, 1, steps, device=device).unsqueeze(1)
    z = (1 - t) * mu_a + t * mu_b
    _save_grid(_grid(torch.sigmoid(model.decode(z)), steps), "Interpolacija u latentnom prostoru", path)


@torch.no_grad()
def plot_latent_scatter(model, x, y, device, path):
    """Latentne srednje vrednosti obojene ciframa (za latent_dim > 2 koristi se PCA)."""
    model.eval()
    mus = []
    for i in range(0, len(x), 1000):
        mu, _ = model.encode(x[i:i + 1000].to(device))
        mus.append(mu.cpu())
    mu = torch.cat(mus).numpy()
    if mu.shape[1] > 2:
        mu = PCA(n_components=2).fit_transform(mu)
        xl, yl = "PCA 1", "PCA 2"
    else:
        xl, yl = "z1", "z2"
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(mu[:, 0], mu[:, 1], c=y.numpy(), cmap="tab10", s=3, alpha=0.7)
    plt.colorbar(sc, ticks=range(10), label="cifra")
    plt.xlabel(xl)
    plt.ylabel(yl)
    plt.title("Latentni prostor (test skup)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


@torch.no_grad()
def plot_manifold(model, device, path, n: int = 20, lim: float = 3.0):
    """Mreza dekodiranih tacaka; samo za latent_dim == 2."""
    model.eval()
    axis = torch.linspace(-lim, lim, n)
    zz = torch.stack(torch.meshgrid(axis, axis.flip(0), indexing="xy"), dim=-1).reshape(-1, 2)
    imgs = torch.sigmoid(model.decode(zz.to(device)))
    _save_grid(_grid(imgs, n), "Manifold: dekodirana mreza latentnog prostora", path)
