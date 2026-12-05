"""Pravi tabele (Excel) i grafikone na osnovu rezultata iz results/.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.reporting import load_folds, load_history, summarize  # noqa: E402


def autosize(writer, sheet, df):
    ws = writer.sheets[sheet]
    for i, col in enumerate(df.columns, start=1):
        width = max(len(str(col)), *(len(f"{v:.4g}" if isinstance(v, float) else str(v)) for v in df[col])) + 2
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = min(width, 40)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args(argv)
    res = Path(args.results_dir)
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    folds, hist = load_folds(res), load_history(res)
    summary = summarize(folds)
    env_path = res / "environment.json"
    env = pd.DataFrame(json.loads(env_path.read_text()).items(), columns=["stavka", "vrednost"]) \
        if env_path.exists() else pd.DataFrame(columns=["stavka", "vrednost"])

    with pd.ExcelWriter(res / "rezultati.xlsx", engine="openpyxl") as w:
        for name, df in [("Prosek po konfiguraciji", summary), ("Po foldu", folds),
                         ("Istorija po epohama", hist), ("Okruzenje", env)]:
            df.to_excel(w, sheet_name=name, index=False)
            autosize(w, name, df)

    # 1) Cross-validacija: -ELBO po konfiguraciji (prosek, std i pojedinacni foldovi)
    order = list(summary["config"])
    plt.figure(figsize=(9, 5))
    plt.bar(order, summary["val_neg_elbo_mean"], yerr=summary["val_neg_elbo_std"], capsize=4, alpha=0.6)
    for i, c in enumerate(order):
        vals = folds.loc[folds["config"] == c, "val_neg_elbo"]
        plt.scatter([i] * len(vals), vals, color="black", s=12, zorder=3)
    lo, hi = folds["val_neg_elbo"].min(), folds["val_neg_elbo"].max()
    plt.ylim(lo - 0.3 * (hi - lo + 1), hi + 0.3 * (hi - lo + 1))
    plt.ylabel("validacioni -ELBO (manje je bolje)")
    plt.title("Cross-validacija: prosek +- std i vrednosti po foldu")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "cv_val_neg_elbo.png", dpi=150)
    plt.close()

    # 2) Learning curves (prosek po foldovima)
    mean_hist = hist.groupby(["config", "epoch"], as_index=False)[["train_neg_elbo", "val_neg_elbo"]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for c in order:
        d = mean_hist[mean_hist["config"] == c]
        ax[0].plot(d["epoch"], d["train_neg_elbo"], label=c)
        ax[1].plot(d["epoch"], d["val_neg_elbo"], label=c)
    ax[0].set_title("Trening -ELBO po epohi (prosek foldova)")
    ax[1].set_title("Validacija -ELBO po epohi (prosek foldova)")
    for a in ax:
        a.set_xlabel("epoha")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("-ELBO")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "learning_curves.png", dpi=150)
    plt.close()

    # 3) Vreme treniranja, vreme inferencije, velicina modela
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
    for a, col, title in zip(ax, ["train_time_s_mean", "inference_ms_per_sample_mean", "model_size_mb"],
                             ["Vreme treniranja po foldu (s)", "Inferencija (ms po slici)", "Velicina modela (MB)"]):
        a.bar(summary["config"], summary[col], alpha=0.7)
        a.set_title(title)
        a.tick_params(axis="x", rotation=40)
    plt.tight_layout()
    plt.savefig(fig_dir / "time_and_size.png", dpi=150)
    plt.close()

    print(summary[["config", "val_neg_elbo_mean", "val_neg_elbo_std", "train_time_s_mean"]].to_string(index=False))
    print(f"\nNajbolja konfiguracija: {order[0]}\nSacuvano u {res}/rezultati.xlsx i {fig_dir}/")


if __name__ == "__main__":
    main()
