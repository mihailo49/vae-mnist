"""Finalno treniranje, evaluacija na test skupu i vizualizacija rezultata.

MNIST trening skup se stratifikovano deli na 90% za treniranje i 10%
za validaciju. Zvanicni MNIST test skup se koristi za finalnu evaluaciju.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import viz  # noqa: E402
from src.data import prepare_data  # noqa: E402
from src.reporting import best_config, load_folds  # noqa: E402
from src.train import evaluate, measure_inference, train_model  # noqa: E402
from src.utils import environment_info, get_device, set_seed  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=None, help="ime konfiguracije (podrazumevano najbolja iz CV)"
    )
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--experiment", default="vae-mnist-final")
    args = ap.parse_args(argv)

    res = Path(args.results_dir)
    name = args.config or best_config(load_folds(res))
    cfg = json.loads((Path(args.configs_dir) / f"{name}.json").read_text())
    if args.epochs:
        cfg["epochs"] = args.epochs
    out = res / "final" / name
    out.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    set_seed(args.seed)
    x, y, x_te, y_te = prepare_data(report_path=str(res / "data_report.json"))
    tr, va = train_test_split(
        np.arange(len(y)), test_size=0.1, stratify=y.numpy(), random_state=args.seed
    )
    tr, va = torch.from_numpy(tr), torch.from_numpy(va)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"final_{name}"):
        params = {
            key: str(value) if isinstance(value, (list, tuple)) else value
            for key, value in cfg.items()
        }
        params.update(
            seed=args.seed,
            device=str(device),
            n_train=len(tr),
            n_val=len(va),
            n_test=len(x_te),
        )
        mlflow.log_params(params)
        mlflow.set_tags({f"env.{key}": str(value) for key, value in environment_info().items()})

        def log_epoch(row):
            epoch_metrics = {key: value for key, value in row.items() if key != "epoch"}
            mlflow.log_metrics(epoch_metrics, step=row["epoch"])

        model, _, t_train = train_model(
            cfg, x[tr], x[va], device, args.seed, log_fn=log_epoch
        )
        test = evaluate(model, x_te, cfg["batch_size"], cfg["beta"], device)
        metrics = {
            "test_neg_elbo": test["neg_elbo"],
            "test_recon": test["recon"],
            "test_kl": test["kl"],
            "train_time_s": t_train,
            "inference_ms_per_sample": measure_inference(model, x_te, device),
        }
        mlflow.log_metrics(metrics)
        (out / "test_metrics.json").write_text(json.dumps({"config": name, **metrics}, indent=2))
        torch.save(model.state_dict(), out / "model.pt")

        viz.plot_reconstructions(model, x_te, device, out / "reconstructions.png")
        viz.plot_samples(model, device, out / "samples.png")
        a, b = x_te[int((y_te == 1).nonzero()[0])], x_te[int((y_te == 7).nonzero()[0])]
        viz.plot_interpolation(model, a, b, device, out / "interpolation_1_to_7.png")
        viz.plot_latent_scatter(model, x_te, y_te, device, out / "latent_space.png")
        if cfg["latent_dim"] == 2:
            viz.plot_manifold(model, device, out / "manifold.png")
        for f in out.glob("*.png"):
            mlflow.log_artifact(str(f))

    print(f"Test -ELBO ({name}): {test['neg_elbo']:.2f} | slike u {out}/")


if __name__ == "__main__":
    main()
