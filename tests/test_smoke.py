"""Brzi test celog toka (lazni MNIST, 1 epoha) - ne zahteva internet."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import final_eval  # noqa: E402
import make_report  # noqa: E402
import run_experiments  # noqa: E402
from src import data  # noqa: E402


def fake_mnist(root="data/raw"):
    rng = np.random.default_rng(0)

    def make(n):
        x = (rng.integers(0, 256, (n, 28, 28)) * (rng.random((n, 28, 28)) > 0.7)).astype(np.uint8)
        x[:, 0, 0] = np.arange(n) % 251 + 1  # obezbedi da nema duplikata
        x[:, 0, 1] = np.arange(n) // 251 + 1
        return x, (np.arange(n) % 10).astype(np.int64)

    x_tr, y_tr = make(1200)
    x_te, y_te = make(300)
    return x_tr, y_tr, x_te, y_te


def test_full_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "load_raw_mnist", fake_mnist)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    base = {"hidden_dims": [32], "beta": 1.0, "lr": 0.001, "batch_size": 64, "epochs": 1}
    for name, extra in [("t_mlp", {"model": "mlp", "latent_dim": 2}),
                        ("t_conv", {"model": "conv", "channels": [4, 8], "latent_dim": 4})]:
        (cfg_dir / f"{name}.json").write_text(json.dumps({"name": name, **base, **extra}))

    res = tmp_path / "results"
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_experiments.main(["--configs-dir", str(cfg_dir), "--results-dir", str(res), "--folds", "2",
                          "--subset", "600", "--device", "cpu", "--tracking-uri", uri])
    assert (res / "folds_t_mlp.csv").exists() and (res / "history_t_conv.csv").exists()

    make_report.main(["--results-dir", str(res)])
    assert (res / "rezultati.xlsx").exists()
    assert (res / "figures" / "learning_curves.png").exists()

    final_eval.main(["--configs-dir", str(cfg_dir), "--results-dir", str(res), "--config", "t_mlp",
                     "--device", "cpu", "--tracking-uri", uri])
    assert (res / "final" / "t_mlp" / "manifold.png").exists()
    final_eval.main(["--configs-dir", str(cfg_dir), "--results-dir", str(res),
                     "--device", "cpu", "--tracking-uri", uri])  # najbolja iz CV
