"""Cross-validacija svih konfiguracija iz configs/ uz MLflow logovanje.
"""
import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd

from src.data import make_folds, prepare_data, stratified_subset
from src.model import build_model, count_parameters, model_size_mb
from src.train import measure_inference, resource_usage, train_model
from src.utils import environment_info, get_device, set_seed


def load_configs(config_dir: str, names=None, epochs=None):
    configs = [json.loads(p.read_text()) for p in sorted(Path(config_dir).glob("*.json"))]
    if names:
        configs = [c for c in configs if c["name"] in names]
        missing = set(names) - {c["name"] for c in configs}
        if missing:
            raise SystemExit(f"Nepoznate konfiguracije: {sorted(missing)}")
    if epochs:
        for c in configs:
            c["epochs"] = epochs
    return configs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=None, help="imena konfiguracija (podrazumevano sve)")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--subset", type=int, default=0, help="stratifikovani podskup (0 = ceo skup)")
    ap.add_argument("--epochs", type=int, default=None, help="prepisuje broj epoha iz konfiguracija")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--experiment", default="vae-mnist-cv")
    args = ap.parse_args(argv)

    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    set_seed(args.seed)
    env = environment_info()
    (results / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    x, y, _, _ = prepare_data(report_path=str(results / "data_report.json"))
    x, y = stratified_subset(x, y, args.subset, args.seed)
    folds = make_folds(y, args.folds, args.seed)
    configs = load_configs(args.configs_dir, args.configs, args.epochs)
    print(f"Uredjaj: {device} | uzoraka: {len(x)} | foldova: {args.folds} | konfiguracija: {len(configs)}")

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    for cfg in configs:
        fold_rows, hist_rows = [], []
        with mlflow.start_run(run_name=cfg["name"]):
            mlflow.log_params({k: (str(v) if isinstance(v, (list, tuple)) else v) for k, v in cfg.items()})
            mlflow.log_params({"seed": args.seed, "n_folds": args.folds,
                               "subset": args.subset, "device": str(device)})
            mlflow.set_tags({f"env.{k}": str(v) for k, v in env.items()})

            for k, (tr_idx, va_idx) in enumerate(folds, start=1):
                with mlflow.start_run(run_name=f"{cfg['name']}_fold{k}", nested=True):
                    mlflow.log_params({"fold": k, "fold_seed": args.seed + k})

                    def log_epoch(row):
                        mlflow.log_metrics({m: v for m, v in row.items() if m != "epoch"}, step=row["epoch"])

                    model, hist, t_train = train_model(cfg, x[tr_idx], x[va_idx], device,
                                                       seed=args.seed + k, log_fn=log_epoch)
                    last = hist[-1]
                    row = {
                        "config": cfg["name"], "model": cfg["model"], "fold": k,
                        "n_folds": args.folds, "subset": args.subset, "seed": args.seed + k,
                        "epochs": cfg["epochs"], "latent_dim": cfg["latent_dim"],
                        "beta": cfg["beta"], "lr": cfg["lr"], "batch_size": cfg["batch_size"],
                        "val_neg_elbo": last["val_neg_elbo"], "val_recon": last["val_recon"],
                        "val_kl": last["val_kl"], "val_loss": last["val_loss"],
                        "train_neg_elbo": last["train_neg_elbo"],
                        "train_time_s": t_train,
                        "inference_ms_per_sample": measure_inference(model, x[va_idx], device),
                        "n_params": count_parameters(model),
                        "model_size_mb": model_size_mb(model),
                        **resource_usage(device),
                    }
                    mlflow.log_metrics({m: v for m, v in row.items()
                                        if isinstance(v, float) and m.startswith(
                                            ("val_", "train_", "inference", "model_size", "ram", "gpu"))})
                    fold_rows.append(row)
                    hist_rows += [{"config": cfg["name"], "fold": k, **h} for h in hist]
                    print(f"[{cfg['name']}] fold {k}/{args.folds}: val -ELBO = {row['val_neg_elbo']:.2f} "
                          f"({t_train:.0f}s)")

            df = pd.DataFrame(fold_rows)
            mlflow.log_metrics({"cv_val_neg_elbo_mean": df["val_neg_elbo"].mean(),
                                "cv_val_neg_elbo_std": df["val_neg_elbo"].std(ddof=0),
                                "cv_train_time_s_mean": df["train_time_s"].mean()})
            print(f"==> {cfg['name']}: -ELBO = {df['val_neg_elbo'].mean():.2f} +- {df['val_neg_elbo'].std(ddof=0):.2f}")

        # CSV po konfiguraciji, da ponovno pokretanje jedne konfiguracije ne brise ostale
        df.to_csv(results / f"folds_{cfg['name']}.csv", index=False)
        pd.DataFrame(hist_rows).to_csv(results / f"history_{cfg['name']}.csv", index=False)


if __name__ == "__main__":
    main()
