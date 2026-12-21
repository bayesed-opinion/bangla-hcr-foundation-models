"""Tables and figures from the linear-probe runs (RUNS/probes.csv, RUNS/preds/).

Outputs (RUNS/tables/, notes/figures/):
  indomain.md / .csv     full-data in-domain test accuracy (95% CI) and macro-F1   (RQ1, RQ2)
  pairs.csv              paired accuracy differences between backbones, with 95% CI
  cross.md / .csv        train-dataset x test-dataset accuracy, full-data probes    (RQ4)
  budgets.csv            mean/sd/min/max over seeds per (model, train, eval, k)      (RQ3)
  label_efficiency.png   in-domain test accuracy vs labels per class

CIs: bootstrap with 2,000 resamples, clustered by writer where writer IDs exist
(BanglaLekha, Ekush), so a writer's images are resampled together; per image for AIBangla.
Paired differences resample the same clusters for both backbones.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import DATA, DATASETS, RUNS  # noqa: E402

NAMES = {"banglalekha": "BanglaLekha", "ekush": "Ekush", "aibangla": "AIBangla"}
# display order: ImageNet baselines first, then foundation models
MODELS = {
    "resnet50_in1k": "ResNet-50 (IN-1k)",
    "vitb16_in21k": "ViT-B/16 (IN-21k)",
    "dinov2_s14": "DINOv2-S/14",
    "dinov2_b14": "DINOv2-B/14",
    "clip_b16": "CLIP ViT-B/16",
    "siglip_b16": "SigLIP ViT-B/16",
    "mae_b16": "MAE ViT-B/16",
    "cnn_scratch": "Small CNN, from scratch",
}
TRAINED = {"cnn_scratch"}   # trained end-to-end (RUNS/cnn.csv); several seeds at full data
# baselines recede in gray; foundation models take validated categorical slots 1-5 in order
STYLE = {
    "resnet50_in1k": dict(color="#8c8c8c", marker="s", ls="--"),
    "vitb16_in21k": dict(color="#8c8c8c", marker="D", ls=":"),
    "dinov2_s14": dict(color="#257de0", marker="o", ls="-"),
    "dinov2_b14": dict(color="#f47230", marker="^", ls="-"),
    "clip_b16": dict(color="#00b894", marker="v", ls="-"),
    "siglip_b16": dict(color="#f2a600", marker="P", ls="-"),
    "mae_b16": dict(color="#ee7fac", marker="X", ls="-"),
    "cnn_scratch": dict(color="#191919", marker="h", ls="-"),
}
B = 2000


def clusters(ds: str, test_rows: np.ndarray) -> np.ndarray:
    g = np.load(DATA / f"{ds}.npz")["groups"][test_rows]
    if g[0] == "":
        return np.arange(len(test_rows))
    return np.unique(g, return_inverse=True)[1]


def boot_acc(correct: np.ndarray, cl: np.ndarray, rng) -> np.ndarray:
    """correct: (M, N) 0/1 for M systems; returns (B, M) bootstrap accuracies."""
    k = cl.max() + 1
    c = np.stack([np.bincount(cl, weights=r, minlength=k) for r in correct])   # (M, k)
    n = np.bincount(cl, minlength=k).astype(float)
    draw = rng.integers(0, k, size=(B, k))
    w = np.stack([np.bincount(d, minlength=k) for d in draw]).astype(float)    # (B, k)
    return (w @ c.T) / (w @ n)[:, None]


def main() -> None:
    df = pd.read_csv(RUNS / "probes.csv", dtype={"k": str})
    if (RUNS / "cnn.csv").exists():
        df = pd.concat([df, pd.read_csv(RUNS / "cnn.csv", dtype={"k": str})], ignore_index=True)
    models = [m for m in MODELS if m in set(df.model)]
    tabs = RUNS / "tables"
    tabs.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    # ---------- in-domain full-data, with CIs and paired differences ----------
    labels = {ds: np.load(DATA / f"{ds}.npz")["labels"] for ds in DATASETS}
    split = {ds: np.load(DATA / f"{ds}.npz")["split"] for ds in DATASETS}
    rows, pairs = [], []
    for ds in DATASETS:
        te = np.flatnonzero(split[ds] == 2)
        y = labels[ds][te]
        cl = clusters(ds, te)
        # trained models: seed-0 predictions for CIs and paired tests; mean over seeds reported too
        corr = np.stack([np.load(RUNS / "preds" / (f"{m}__{ds}__s0.npz" if m in TRAINED else f"{m}__{ds}.npz"))
                         [f"pred_{ds}"] == y for m in models]).astype(float)
        bs = boot_acc(corr, cl, rng)
        full = df[(df.k == "full") & (df.train_ds == ds) & (df.eval_ds == ds)].groupby("model")
        for i, m in enumerate(models):
            lo, hi = np.percentile(bs[:, i], [2.5, 97.5])
            g = full.get_group(m)
            rows.append({"dataset": ds, "model": m, "acc": g.acc.mean(), "acc_sd": g.acc.std(ddof=1),
                         "n_seeds": len(g), "acc_seed0": corr[i].mean(), "ci_lo": lo, "ci_hi": hi,
                         "macro_f1": g.macro_f1.mean()})
        for i, j in itertools.combinations(range(len(models)), 2):
            d = bs[:, j] - bs[:, i]
            lo, hi = np.percentile(d, [2.5, 97.5])
            pairs.append({"dataset": ds, "a": models[i], "b": models[j],
                          "b_minus_a": corr[j].mean() - corr[i].mean(), "ci_lo": lo, "ci_hi": hi,
                          "significant": not (lo <= 0 <= hi)})
    ind = pd.DataFrame(rows)
    ind.to_csv(tabs / "indomain.csv", index=False)
    pd.DataFrame(pairs).to_csv(tabs / "pairs.csv", index=False)

    lines = ["| Backbone | " + " | ".join(NAMES[d] for d in DATASETS) + " |",
             "|---|" + "---|" * len(DATASETS)]
    for m in models:
        cells = []
        for ds in DATASETS:
            r = ind[(ind.dataset == ds) & (ind.model == m)].iloc[0]
            if m in TRAINED:
                cells.append(f"{100 * r.acc:.2f} ± {100 * r.acc_sd:.2f} (n={r.n_seeds}) · F1 {100 * r.macro_f1:.2f}")
            else:
                cells.append(f"{100 * r.acc:.2f} [{100 * r.ci_lo:.2f}, {100 * r.ci_hi:.2f}] · F1 {100 * r.macro_f1:.2f}")
        lines.append(f"| {MODELS[m]} | " + " | ".join(cells) + " |")
    (tabs / "indomain.md").write_text(
        "Full data, in-domain test accuracy % · macro-F1 %. Linear probes: [95% CI, writer-clustered "
        "bootstrap]. Trained models: mean ± sd over seeds.\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8")

    # ---------- cross-dataset (full-data probes) ----------
    cr = df[df.k == "full"].pivot_table(index=["model", "train_ds"], columns="eval_ds", values="acc")
    cr.to_csv(tabs / "cross.csv")
    out = []
    for m in models:
        out.append(f"\n**{MODELS[m]}** (rows: trained on; columns: tested on)\n")
        out.append("| train \\ test | " + " | ".join(NAMES[d] for d in DATASETS) + " |")
        out.append("|---|" + "---|" * len(DATASETS))
        for t in DATASETS:
            out.append(f"| {NAMES[t]} | " + " | ".join(f"{100 * cr.loc[(m, t), e]:.1f}" for e in DATASETS) + " |")
    off = [(m, np.mean([cr.loc[(m, t), e] for t in DATASETS for e in DATASETS if t != e]),
            np.mean([cr.loc[(m, t), t] for t in DATASETS])) for m in models]
    summ = ["| Backbone | mean in-domain | mean cross-dataset | retained |", "|---|---|---|---|"]
    summ += [f"| {MODELS[m]} | {100 * i:.1f} | {100 * o:.1f} | {100 * o / i:.0f}% |" for m, o, i in off]
    (tabs / "cross.md").write_text("Cross-dataset accuracy % (full training data; trained models averaged over seeds)\n\n" + "\n".join(summ)
                                   + "\n" + "\n".join(out) + "\n", encoding="utf-8")

    # ---------- label budgets ----------
    bud = df[df.k != "full"].copy()
    bud["k"] = bud.k.astype(int)
    agg = (bud.groupby(["model", "train_ds", "eval_ds", "k"]).acc
           .agg(["mean", "std", "min", "max", "count"]).reset_index())
    agg.to_csv(tabs / "budgets.csv", index=False)

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(12, 3.9), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        a = agg[(agg.train_ds == ds) & (agg.eval_ds == ds)]
        ks = sorted(a.k.unique())
        xfull = ks[-1] * 4 if ks else 1
        for m in models:
            s = a[a.model == m].sort_values("k")
            st = STYLE[m]
            ax.fill_between(s.k, 100 * s["min"], 100 * s["max"], color=st["color"], alpha=0.12, lw=0)
            ax.plot(s.k, 100 * s["mean"], color=st["color"], ls=st["ls"], lw=2, marker=st["marker"],
                    ms=6, mec="white", mew=1, label=MODELS[m])
            f = ind[(ind.dataset == ds) & (ind.model == m)]
            if len(f):
                ax.plot([xfull], [100 * f.acc.iloc[0]], color=st["color"], marker=st["marker"], ms=7,
                        mec="white", mew=1, ls="none")
        ax.set_xscale("log")
        ax.set_xticks(ks + [xfull])
        ax.set_xticklabels([str(k) for k in ks] + ["all"], fontsize=8)
        ax.minorticks_off()
        ax.set_title(NAMES[ds], fontsize=11, color="#191919")
        ax.set_xlabel("labelled images per class", fontsize=9, color="#666666")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bfbfbf")
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0].set_ylabel("test accuracy (%)", fontsize=9, color="#666666")
    axes[0].set_ylim(0, 100)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=(len(models) + 1) // 2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Frozen-feature linear probes vs a small CNN trained from scratch "
                 "(mean of 5 label draws; band = min-max)",
                 fontsize=10.5, color="#191919", y=0.99)
    fig.tight_layout(rect=(0, 0.11, 1, 0.96))
    figp = ROOT / "notes" / "figures" / "label_efficiency.png"
    fig.savefig(figp, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", figp)
    print((tabs / "indomain.md").read_text(encoding="utf-8"))
    print((tabs / "cross.md").read_text(encoding="utf-8").split("\n\n**")[0])


if __name__ == "__main__":
    main()
