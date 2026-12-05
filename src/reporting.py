"""Ucitavanje CSV rezultata i pravljenje tabela sa prosecima po konfiguraciji."""
from pathlib import Path

import pandas as pd


def load_folds(results_dir: str = "results") -> pd.DataFrame:
    files = sorted(Path(results_dir).glob("folds_*.csv"))
    if not files:
        raise FileNotFoundError(f"Nema folds_*.csv u {results_dir}. Prvo pokreni run_experiments.py")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_history(results_dir: str = "results") -> pd.DataFrame:
    files = sorted(Path(results_dir).glob("history_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    g = folds.groupby("config")
    out = pd.DataFrame({
        "model": g["model"].first(),
        "latent_dim": g["latent_dim"].first(),
        "beta": g["beta"].first(),
        "lr": g["lr"].first(),
        "n_folds": g["fold"].count(),
        "val_neg_elbo_mean": g["val_neg_elbo"].mean(),
        "val_neg_elbo_std": g["val_neg_elbo"].std(ddof=0),
        "val_recon_mean": g["val_recon"].mean(),
        "val_kl_mean": g["val_kl"].mean(),
        "train_time_s_mean": g["train_time_s"].mean(),
        "inference_ms_per_sample_mean": g["inference_ms_per_sample"].mean(),
        "n_params": g["n_params"].first(),
        "model_size_mb": g["model_size_mb"].first(),
        "ram_rss_mb_mean": g["ram_rss_mb"].mean(),
        "gpu_mem_mb_max": g["gpu_mem_mb"].max(),
    })
    return out.sort_values("val_neg_elbo_mean").reset_index()


def best_config(folds: pd.DataFrame) -> str:
    return summarize(folds).iloc[0]["config"]
