"""Arhitekture VAE modela (MLP i konvolucioni)."""
import torch
from torch import nn


class BaseVAE(nn.Module):
    latent_dim: int

    def encode(self, x):
        raise NotImplementedError

    def decode(self, z):
        raise NotImplementedError

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar  # decode vraca logite (bez sigmoid)

    @torch.no_grad()
    def sample(self, n: int, device) -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, device=device)
        return torch.sigmoid(self.decode(z))


class MLPVAE(BaseVAE):
    def __init__(self, latent_dim: int = 16, hidden_dims=(512, 256), input_dim: int = 784):
        super().__init__()
        self.latent_dim = latent_dim
        enc, prev = [], input_dim
        for h in hidden_dims:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.encoder = nn.Sequential(*enc)
        self.fc_mu = nn.Linear(prev, latent_dim)
        self.fc_logvar = nn.Linear(prev, latent_dim)

        dec, prev = [], latent_dim
        for h in reversed(hidden_dims):
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        h = self.encoder(x.flatten(1))
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.decoder(z).view(-1, 1, 28, 28)


class ConvVAE(BaseVAE):
    def __init__(self, latent_dim: int = 16, channels=(32, 64)):
        super().__init__()
        self.latent_dim = latent_dim
        c1, c2 = channels
        self.c2 = c2
        flat = c2 * 7 * 7
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c1, 4, 2, 1), nn.ReLU(),    # 28 -> 14
            nn.Conv2d(c1, c2, 4, 2, 1), nn.ReLU(),   # 14 -> 7
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Sequential(nn.Linear(latent_dim, flat), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(c1, 1, 4, 2, 1),              # 14 -> 28 (logiti)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.decoder(self.fc_dec(z).view(-1, self.c2, 7, 7))


def build_model(cfg: dict) -> BaseVAE:
    if cfg["model"] == "mlp":
        return MLPVAE(cfg["latent_dim"], tuple(cfg.get("hidden_dims", (512, 256))))
    if cfg["model"] == "conv":
        return ConvVAE(cfg["latent_dim"], tuple(cfg.get("channels", (32, 64))))
    raise ValueError(f"Nepoznat tip modela: {cfg['model']}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 2
