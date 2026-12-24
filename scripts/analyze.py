"""All headline tables and figures: frozen probes, the small CNN, full fine-tuning and LoRA.

Reads RUNS/{probes,cnn,finetune}.csv and RUNS/preds/ (set BHCR_RUNS, e.g. runs/v5). Systems with
incomplete full-data results are left out of the full-data tables (and listed), so this can be run
while the grid is still going.

Outputs (RUNS/tables/, RUNS/figures/):
  indomain.md/.csv     full-data in-domain test accuracy, 95% CI (writer-clustered bootstrap), macro-F1
  pairs.csv            paired accuracy differences (same bootstrap clusters), all pairs
  pairs_key.md         the comparisons the paper needs: FT/LoRA vs own probe, FT vs LoRA, best vs CNN
  cross.md/.csv        train x test accuracy and retention (mean cross / mean in-domain)
  budgets.csv          mean/sd/min/max over seeds per (system, train, eval, k)
  label_efficiency_probes.png   probes vs CNN over label budgets
  label_efficiency_ft.png       per backbone: probe vs LoRA vs full FT, CNN as reference (supplement)
  label_efficiency_main.png/.pdf  paper figure: foundation models (mean, band = min-max) vs CNN and ResNet-50 FT
  cross_retention.png           in-domain vs cross-dataset accuracy per system
Trained systems (CNN, FT, LoRA): tables report mean ± sd over seeds; CIs and paired tests use seed 0.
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
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_probes import MODELS, NAMES, STYLE, boot_acc, clusters  # noqa: E402
from src.paths import DATA, DATASETS, RUNS  # noqa: E402

BACKBONES = [m for m in MODELS if m != "cnn_scratch"]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bfbfbf"
# method encoding for the fine-tuning figure: probe recedes (gray dashed), LoRA / full FT take
# categorical slots 1 and 2, CNN is the black reference
METHOD = {"probe": dict(color="#8c8c8c", ls="--", marker="o", label="frozen + linear probe"),
          "lora": dict(color="#257de0", ls="-", marker="s", label="LoRA"),
          "ft": dict(color="#f47230", ls="-", marker="^", label="full fine-tuning"),
          "cnn": dict(color="#191919", ls=":", marker="h", label="small CNN from scratch")}


def pretty(s: str) -> str:
    if "+" in s:
        m, meth = s.split("+")
        return f"{MODELS[m]} · {'full FT' if meth == 'ft' else 'LoRA'}"
    return MODELS[s] + ("" if s == "cnn_scratch" else " · probe")


def trained(s: str) -> bool:
    return s == "cnn_scratch" or "+" in s


def pred_file(s: str, ds: str) -> Path:
    return RUNS / "preds" / (f"{s}__{ds}__s0.npz" if trained(s) else f"{s}__{ds}.npz")


def style_axes(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)


def main() -> None:
    parts = [pd.read_csv(RUNS / f, dtype={"k": str}) for f in ("probes.csv", "cnn.csv", "finetune.csv")
             if (RUNS / f).exists()]
    df = pd.concat(parts, ignore_index=True)
    order = BACKBONES + ["cnn_scratch"] + [f"{m}+{x}" for m in BACKBONES for x in ("lora", "ft")]
    systems = [s for s in order if s in set(df.model)]
    complete = [s for s in systems if all(pred_file(s, ds).exists() for ds in DATASETS)
                and all(((df.model == s) & (df.k == "full") & (df.train_ds == t) & (df.eval_ds == e)).any()
                        for t in DATASETS for e in DATASETS)]
    missing = [s for s in systems if s not in complete]
    tabs, figs = RUNS / "tables", RUNS / "figures"
    tabs.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    print(f"{len(complete)} systems with complete full-data results; incomplete: {', '.join(missing) or 'none'}")
    rng = np.random.default_rng(0)

    # ---------- in-domain, full data ----------
    rows, pairs = [], []
    for ds in DATASETS:
        d = np.load(DATA / f"{ds}.npz")
        te = np.flatnonzero(d["split"] == 2)
        y = d["labels"][te]
        corr = np.stack([np.load(pred_file(s, ds))[f"pred_{ds}"] == y for s in complete]).astype(float)
        bs = boot_acc(corr, clusters(ds, te), rng)
        full = df[(df.k == "full") & (df.train_ds == ds) & (df.eval_ds == ds)].groupby("model")
        for i, s in enumerate(complete):
            g = full.get_group(s)
            lo, hi = np.percentile(bs[:, i], [2.5, 97.5])
            rows.append({"dataset": ds, "system": s, "acc": g.acc.mean(), "acc_sd": g.acc.std(ddof=1),
                         "n_seeds": len(g), "acc_seed0": corr[i].mean(), "ci_lo": lo, "ci_hi": hi,
                         "macro_f1": g.macro_f1.mean()})
        for i, j in itertools.combinations(range(len(complete)), 2):
            dd = bs[:, j] - bs[:, i]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            pairs.append({"dataset": ds, "a": complete[i], "b": complete[j],
                          "b_minus_a": corr[j].mean() - corr[i].mean(), "ci_lo": lo, "ci_hi": hi,
                          "significant": not (lo <= 0 <= hi)})
    ind, pr = pd.DataFrame(rows), pd.DataFrame(pairs)
    ind.to_csv(tabs / "indomain.csv", index=False)
    pr.to_csv(tabs / "pairs.csv", index=False)
    lines = ["| System | " + " | ".join(NAMES[d] for d in DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
    for s in complete:
        cells = []
        for ds in DATASETS:
            r = ind[(ind.dataset == ds) & (ind.system == s)].iloc[0]
            mean = (f"{100 * r.acc:.2f} ± {100 * r.acc_sd:.2f}" if trained(s) and r.n_seeds > 1
                    else f"{100 * r.acc:.2f}")
            cells.append(f"{mean} [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}] · F1 {100 * r.macro_f1:.1f}")
        lines.append(f"| {pretty(s)} | " + " | ".join(cells) + " |")
    (tabs / "indomain.md").write_text(
        "Full training data, in-domain test accuracy % (trained systems: mean ± sd over seeds) "
        "[95% CI of the seed-0 model, writer-clustered bootstrap] · macro-F1 %.\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8")

    def diff(a, b, ds):
        r = pr[(pr.dataset == ds) & (((pr.a == a) & (pr.b == b)) | ((pr.a == b) & (pr.b == a)))]
        if not len(r):
            return "–"
        r = r.iloc[0]
        sign = 1 if r.b == b else -1
        lo, hi = sorted((sign * r.ci_lo, sign * r.ci_hi))
        star = "*" if r.significant else ""
        return f"{100 * sign * r.b_minus_a:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]{star}"

    key = ["Paired differences in full-data in-domain accuracy (percentage points, seed-0 models; "
           "* = 95% CI excludes 0).\n", "| comparison | " + " | ".join(NAMES[d] for d in DATASETS) + " |",
           "|---|" + "---|" * len(DATASETS)]
    for m in BACKBONES:
        for meth in ("lora", "ft"):
            if f"{m}+{meth}" in complete:
                key.append(f"| {MODELS[m]}: {'LoRA' if meth == 'lora' else 'full FT'} − probe | "
                           + " | ".join(diff(m, f"{m}+{meth}", ds) for ds in DATASETS) + " |")
        if f"{m}+ft" in complete and f"{m}+lora" in complete:
            key.append(f"| {MODELS[m]}: full FT − LoRA | "
                       + " | ".join(diff(f"{m}+lora", f"{m}+ft", ds) for ds in DATASETS) + " |")
    if "cnn_scratch" in complete:
        best = ind[ind.system != "cnn_scratch"].groupby("system").acc.mean().idxmax()
        key.append(f"| best system ({pretty(best)}) − CNN | "
                   + " | ".join(diff("cnn_scratch", best, ds) for ds in DATASETS) + " |")
        bp = ind[~ind.system.map(trained)].groupby("system").acc.mean().idxmax()
        key.append(f"| best probe ({pretty(bp)}) − CNN | " + " | ".join(diff("cnn_scratch", bp, ds) for ds in DATASETS) + " |")
    (tabs / "pairs_key.md").write_text("\n".join(key) + "\n", encoding="utf-8")

    # ---------- cross-dataset ----------
    cr = df[df.k == "full"].groupby(["model", "train_ds", "eval_ds"]).acc.mean().unstack("eval_ds")
    cr.to_csv(tabs / "cross.csv")
    ret = []
    for s in complete:
        i_ = np.mean([cr.loc[(s, t), t] for t in DATASETS])
        o_ = np.mean([cr.loc[(s, t), e] for t in DATASETS for e in DATASETS if t != e])
        to_ai = np.mean([cr.loc[(s, t), "aibangla"] for t in DATASETS if t != "aibangla"])
        from_ai = np.mean([cr.loc[(s, "aibangla"), e] for e in DATASETS if e != "aibangla"])
        ret.append({"system": s, "indomain": i_, "cross": o_, "retained": o_ / i_, "scans_to_ai": to_ai,
                    "ai_to_scans": from_ai})
    ret = pd.DataFrame(ret)
    out = ["Cross-dataset accuracy % (full training data; trained systems averaged over seeds)\n",
           "| System | mean in-domain | mean cross-dataset | retained | scans → AIBangla | AIBangla → scans |",
           "|---|---|---|---|---|---|"]
    out += [f"| {pretty(r.system)} | {100 * r.indomain:.1f} | {100 * r.cross:.1f} | {100 * r.retained:.0f}% | "
            f"{100 * r.scans_to_ai:.1f} | {100 * r.ai_to_scans:.1f} |" for r in ret.itertuples()]
    (tabs / "cross.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    # ---------- label budgets ----------
    bud = df[df.k != "full"].copy()
    bud["k"] = bud.k.astype(int)
    agg = bud.groupby(["model", "train_ds", "eval_ds", "k"]).acc.agg(["mean", "std", "min", "max", "count"]).reset_index()
    agg.to_csv(tabs / "budgets.csv", index=False)
    full_mean = df[df.k == "full"].groupby(["model", "train_ds", "eval_ds"]).acc.mean()

    # figure: per backbone (columns) and dataset (rows): probe vs LoRA vs full FT, CNN as reference
    fig, axes = plt.subplots(len(DATASETS), len(BACKBONES), figsize=(2.05 * len(BACKBONES), 2.2 * len(DATASETS)),
                             sharex=True, sharey="row")
    for r, ds in enumerate(DATASETS):
        a = agg[(agg.train_ds == ds) & (agg.eval_ds == ds)]
        ks = sorted(a.k.unique())
        xf = ks[-1] * 4
        for c, m in enumerate(BACKBONES):
            ax = axes[r, c]
            for meth, s in (("cnn", "cnn_scratch"), ("probe", m), ("lora", f"{m}+lora"), ("ft", f"{m}+ft")):
                g = a[a.model == s].sort_values("k")
                if not len(g):
                    continue
                st = METHOD[meth]
                ax.fill_between(g.k, 100 * g["min"], 100 * g["max"], color=st["color"], alpha=0.12, lw=0)
                ax.plot(g.k, 100 * g["mean"], color=st["color"], ls=st["ls"], lw=1.6, marker=st["marker"], ms=3.5,
                        mec="white", mew=0.6, label=st["label"] if (r, c) == (0, 0) else None)
                if (s, ds, ds) in full_mean.index:
                    ax.plot([xf], [100 * full_mean[(s, ds, ds)]], color=st["color"], marker=st["marker"], ms=4.5,
                            mec="white", mew=0.6, ls="none")
            ax.set_xscale("log")
            ax.set_xticks([1, 10, 100, xf])
            ax.set_xticklabels(["1", "10", "100", "all"], fontsize=7)
            ax.minorticks_off()
            style_axes(ax)
            if r == 0:
                ax.set_title(MODELS[m].replace(" (", "\n("), fontsize=8.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"{NAMES[ds]}\naccuracy (%)", fontsize=8.5, color=MUTED)
        axes[r, 0].set_ylim(0, 100)
    for ax in axes[-1]:
        ax.set_xlabel("labels per class", fontsize=7.5, color=MUTED)
    from matplotlib.lines import Line2D   # legend from the method encoding: panel (0,0) (ResNet) has no LoRA
    h = [Line2D([], [], color=METHOD[m]["color"], ls=METHOD[m]["ls"], marker=METHOD[m]["marker"], lw=1.6, ms=4.5,
                mec="white", mew=0.6) for m in ("cnn", "probe", "lora", "ft")]
    lab = [METHOD[m]["label"] for m in ("cnn", "probe", "lora", "ft")]
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("In-domain test accuracy vs labels per class: frozen probe, LoRA and full fine-tuning of each "
                 "backbone (mean over label draws; band = min-max; right-most point = all labels)",
                 fontsize=10, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(figs / "label_efficiency_ft.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # main paper figure: per dataset, mean over the five foundation models (band = min-max over models)
    # for frozen probe / LoRA / full FT, with the CNN and fine-tuned ImageNet ResNet-50 as references
    fms = ["dinov2_s14", "dinov2_b14", "clip_b16", "siglip_b16", "mae_b16"]
    lines = [("small CNN from scratch", ["cnn_scratch"], dict(color="#191919", ls=":", marker="h")),
             ("ResNet-50 (ImageNet), full fine-tuning", ["resnet50_in1k+ft"], dict(color="#00b894", ls="-", marker="D")),
             ("foundation models, frozen + linear probe", fms, dict(color="#8c8c8c", ls="--", marker="o")),
             ("foundation models, LoRA", [f"{m}+lora" for m in fms], dict(color="#257de0", ls="-", marker="s")),
             ("foundation models, full fine-tuning", [f"{m}+ft" for m in fms], dict(color="#f47230", ls="-", marker="^"))]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(11.5, 3.7), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        a = agg[(agg.train_ds == ds) & (agg.eval_ds == ds)]
        ks = sorted(a.k.unique())
        xf = ks[-1] * 4
        for label, members, st_ in lines:
            g = a[a.model.isin(members)].groupby("k")["mean"]
            if not len(g):
                continue
            mean, lo, hi = g.mean(), g.min(), g.max()
            if len(members) > 1:
                ax.fill_between(mean.index, 100 * lo, 100 * hi, color=st_["color"], alpha=0.14, lw=0)
            ax.plot(mean.index, 100 * mean, lw=1.8, ms=4.5, mec="white", mew=0.7, label=label, **st_)
            fm = [full_mean[(m, ds, ds)] for m in members if (m, ds, ds) in full_mean.index]
            if fm:
                ax.plot([xf], [100 * np.mean(fm)], ls="none", ms=5.5, mec="white", mew=0.7,
                        color=st_["color"], marker=st_["marker"])
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500, xf])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "500", "all"], fontsize=7.5)
        ax.minorticks_off()
        style_axes(ax)
        ax.set_title(NAMES[ds], fontsize=10.5, color=INK)
        ax.set_xlabel("labelled images per character", fontsize=8.5, color=MUTED)
    axes[0].set_ylabel("test accuracy (%)", fontsize=8.5, color=MUTED)
    axes[0].set_ylim(0, 100)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(figs / "label_efficiency_main.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(figs / "label_efficiency_main.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # figure: in-domain vs cross-dataset accuracy per system (dumbbell), sorted by in-domain
    rr = ret.sort_values("indomain")
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(rr) + 1.2))
    yy = np.arange(len(rr))
    ax.hlines(yy, 100 * rr.cross, 100 * rr.indomain, color=AXIS, lw=2)
    ax.plot(100 * rr.indomain, yy, "o", color="#257de0", ms=7, mec="white", mew=1, label="mean in-domain")
    ax.plot(100 * rr.cross, yy, "D", color="#f47230", ms=6, mec="white", mew=1, label="mean cross-dataset")
    for y_, r_ in zip(yy, rr.itertuples()):
        ax.text(100 * r_.indomain + 0.6, y_, f"{100 * r_.retained:.0f}% retained", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(yy)
    ax.set_yticklabels([pretty(s) for s in rr.system], fontsize=8, color=INK)
    ax.set_xlabel("test accuracy (%)", fontsize=8.5, color=MUTED)
    style_axes(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Full training data: in-domain vs cross-dataset accuracy (mean over the 3 datasets / 6 transfers)",
                 fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(figs / "cross_retention.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for f in ("indomain.md", "pairs_key.md", "cross.md"):
        print("\n" + (tabs / f).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
