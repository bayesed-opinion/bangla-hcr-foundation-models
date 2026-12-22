"""Error analysis: which characters are confused, and is that shared across models and datasets?

Uses full-training-data test predictions in RUNS/preds/:
  probes   <model>__<train_ds>.npz                    (one fit)
  trained  <system>__<train_ds>__s<seed>.npz           (CNN, fine-tuned "+ft" / "+lora"; seeds pooled)
Fine-tuned systems are picked up automatically once their predictions exist.

Outputs (RUNS/tables/errors/, notes/figures/):
  per_class.csv          dataset, system, class, n, acc (in-domain test)
  confusions.csv         dataset, system, true, pred, count, rate = count / n(true)   (off-diagonal)
  top_pairs.md           most-confused unordered pairs per dataset for the headline systems
  agreement.md           do systems / datasets fail on the same classes and pairs?
  cross_drop.csv/.md     per-class accuracy lost when tested on another dataset (domain shift)
  confusion_pairs.png    the most-confused pairs, with test images of both characters
  per_class_error.png    per-class error rate, every system, per dataset
"""
from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.classes import CHARS, ROMAN, bangla_font  # noqa: E402
from src.paths import DATA, DATASETS, RUNS  # noqa: E402

NAMES = {"banglalekha": "BanglaLekha", "ekush": "Ekush", "aibangla": "AIBangla"}
PROBES = ["resnet50_in1k", "vitb16_in21k", "dinov2_s14", "dinov2_b14", "clip_b16", "siglip_b16", "mae_b16"]
SHORT = {"resnet50_in1k": "ResNet-50", "vitb16_in21k": "ViT-B (IN-21k)", "dinov2_s14": "DINOv2-S",
         "dinov2_b14": "DINOv2-B", "clip_b16": "CLIP", "siglip_b16": "SigLIP", "mae_b16": "MAE",
         "cnn_scratch": "CNN (scratch)"}
TOP = 10
OUT = RUNS / "tables" / "errors"


def pretty(system: str) -> str:
    if "+" in system:
        m, method = system.split("+")
        return f"{SHORT.get(m, m)} {'full FT' if method == 'ft' else 'LoRA'}"
    return SHORT.get(system, system) + ("" if system == "cnn_scratch" else " probe")


def load_preds() -> dict:
    """(system, train_ds) -> list of dicts {eval_ds: pred array} (one per seed)."""
    out: dict = {}
    for f in sorted((RUNS / "preds").glob("*.npz")):
        m = re.fullmatch(r"(.+?)__(banglalekha|ekush|aibangla)(?:__s(\d+))?", f.stem)
        if not m:
            continue
        system, tds, seed = m.groups()
        if seed is None and system not in PROBES:
            continue
        d = np.load(f)
        out.setdefault((system, tds), []).append({e: d[f"pred_{e}"] for e in DATASETS if f"pred_{e}" in d})
    return out


def confusion(y: np.ndarray, preds: list[np.ndarray]) -> np.ndarray:
    """counts (50, 50) pooled over seeds."""
    c = np.zeros((50, 50))
    for p in preds:
        np.add.at(c, (y, p.astype(int)), 1)
    return c


def sym_pairs(c: np.ndarray) -> pd.DataFrame:
    """unordered pairs: mean of the two directed confusion rates, and share of all errors."""
    rate = c / c.sum(1, keepdims=True)
    err = c.sum() - np.trace(c)
    rows = [{"a": a, "b": b, "rate": (rate[a, b] + rate[b, a]) / 2, "a_to_b": rate[a, b], "b_to_a": rate[b, a],
             "share": (c[a, b] + c[b, a]) / err} for a, b in itertools.combinations(range(50), 2)]
    return pd.DataFrame(rows).sort_values("rate", ascending=False, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {ds: np.load(DATA / f"{ds}.npz") for ds in DATASETS}
    te = {ds: np.flatnonzero(data[ds]["split"] == 2) for ds in DATASETS}
    y = {ds: data[ds]["labels"][te[ds]].astype(int) for ds in DATASETS}
    preds = load_preds()
    systems = sorted({s for s, _ in preds}, key=lambda s: (s not in PROBES, PROBES.index(s) if s in PROBES else 0, s))
    systems = [s for s in systems if all((s, ds) in preds for ds in DATASETS)]
    print("systems:", ", ".join(systems))

    conf = {(s, ds): confusion(y[ds], [p[ds] for p in preds[(s, ds)]]) for s in systems for ds in DATASETS}
    pc_rows, cf_rows = [], []
    for (s, ds), c in conf.items():
        n = c.sum(1)
        for k in range(50):
            pc_rows.append({"dataset": ds, "system": s, "class": k, "char": CHARS[k], "n": int(n[k]),
                            "acc": c[k, k] / n[k]})
            for j in np.flatnonzero(c[k]):
                if j != k:
                    cf_rows.append({"dataset": ds, "system": s, "true": k, "pred": int(j), "count": int(c[k, j]),
                                    "rate": c[k, j] / n[k]})
    pc = pd.DataFrame(pc_rows)
    pc.to_csv(OUT / "per_class.csv", index=False)
    pd.DataFrame(cf_rows).to_csv(OUT / "confusions.csv", index=False)

    # headline systems: best probe overall (MAE), best probe at small budgets (SigLIP), CNN, best FT / LoRA
    acc = pc.groupby(["system", "dataset"]).apply(lambda g: (g.acc * g.n).sum() / g.n.sum(), include_groups=False)
    mean_acc = acc.groupby("system").mean()
    head = [s for s in ["mae_b16", "siglip_b16", "cnn_scratch"] if s in systems]
    for suf in ("+ft", "+lora"):
        ft = [s for s in systems if s.endswith(suf)]
        if ft:
            head.append(max(ft, key=lambda s: mean_acc[s]))

    # ---------- top pairs ----------
    pairs = {(s, ds): sym_pairs(conf[(s, ds)]) for s in systems for ds in DATASETS}
    md = [f"Most-confused character pairs (in-domain test, full training data). Rate = mean of the two "
          f"directed confusion rates (% of the true class's test images); share = % of all the system's errors. "
          f"Trained systems: seeds pooled.\n"]
    for ds in DATASETS:
        md.append(f"\n### {NAMES[ds]}\n")
        md.append("| # | " + " | ".join(f"{pretty(s)} (acc {100 * acc[(s, ds)]:.1f})" for s in head) + " |")
        md.append("|---|" + "---|" * len(head))
        for i in range(TOP):
            cells = []
            for s in head:
                r = pairs[(s, ds)].iloc[i]
                cells.append(f"{CHARS[int(r.a)]}–{CHARS[int(r.b)]} ({ROMAN[int(r.a)]}/{ROMAN[int(r.b)]}) "
                             f"{100 * r.rate:.1f}%, share {100 * r.share:.1f}%")
            md.append(f"| {i + 1} | " + " | ".join(cells) + " |")
        conc = [f"{pretty(s)} {100 * pairs[(s, ds)].share.iloc[:TOP].sum():.0f}%" for s in head]
        md.append(f"\nShare of all errors in the top {TOP} pairs: " + ", ".join(conc) + " (of 1,225 possible pairs).")
    (OUT / "top_pairs.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------- agreement ----------
    ag = ["Do different systems, and different datasets, fail in the same places?\n",
          "Per-class error rates: Spearman correlation between systems (same dataset). "
          f"Top-{TOP} confused pairs: overlap (|A∩B| of {TOP}).\n"]
    for ds in DATASETS:
        err = {s: 1 - pc[(pc.dataset == ds) & (pc.system == s)].sort_values("class").acc.to_numpy() for s in systems}
        rho = [spearmanr(err[a], err[b])[0] for a, b in itertools.combinations(systems, 2)]
        top = {s: {(int(r.a), int(r.b)) for r in pairs[(s, ds)].iloc[:TOP].itertuples()} for s in systems}
        ov = [len(top[a] & top[b]) for a, b in itertools.combinations(systems, 2)]
        common = set.intersection(*top.values())
        ag.append(f"- **{NAMES[ds]}** ({len(systems)} systems): per-class error rho median {np.median(rho):.2f} "
                  f"(range {min(rho):.2f}–{max(rho):.2f}); top-{TOP} overlap median {np.median(ov):.0f} "
                  f"(range {min(ov)}–{max(ov)}); pairs in every system's top {TOP}: "
                  + (", ".join(f"{CHARS[a]}–{CHARS[b]}" for a, b in sorted(common)) or "none"))
    ag.append("\nSame system, different datasets (per-class error rho; top-10 overlap):\n")
    for s in head:
        cells = []
        for d1, d2 in itertools.combinations(DATASETS, 2):
            e1 = 1 - pc[(pc.dataset == d1) & (pc.system == s)].sort_values("class").acc.to_numpy()
            e2 = 1 - pc[(pc.dataset == d2) & (pc.system == s)].sort_values("class").acc.to_numpy()
            t1 = {(int(r.a), int(r.b)) for r in pairs[(s, d1)].iloc[:TOP].itertuples()}
            t2 = {(int(r.a), int(r.b)) for r in pairs[(s, d2)].iloc[:TOP].itertuples()}
            cells.append(f"{NAMES[d1]}–{NAMES[d2]} rho {spearmanr(e1, e2)[0]:.2f}, overlap {len(t1 & t2)}")
        ag.append(f"- {pretty(s)}: " + "; ".join(cells))
    # hardest classes: mean error over all systems and datasets
    hard = pc.groupby("class").acc.mean().sort_values()
    ag.append("\nHardest classes (mean accuracy over all systems and datasets): "
              + ", ".join(f"{CHARS[k]} ({ROMAN[k]}) {100 * a:.1f}%" for k, a in hard.iloc[:8].items()))
    ag.append("Easiest: " + ", ".join(f"{CHARS[k]} ({ROMAN[k]}) {100 * a:.1f}%" for k, a in hard.iloc[-5:].items()))
    (OUT / "agreement.md").write_text("\n".join(ag) + "\n", encoding="utf-8")

    # ---------- cross-dataset: which classes suffer from domain shift ----------
    cd_rows = []
    for s in head:
        for tds, eds in itertools.permutations(DATASETS, 2):
            c = confusion(y[eds], [p[eds] for p in preds[(s, tds)]])
            cross = np.diag(c) / c.sum(1)
            ind = np.diag(conf[(s, eds)]) / conf[(s, eds)].sum(1)
            for k in range(50):
                cd_rows.append({"system": s, "train_ds": tds, "eval_ds": eds, "class": k, "char": CHARS[k],
                                "acc_indomain": ind[k], "acc_cross": cross[k], "drop": ind[k] - cross[k]})
    cd = pd.DataFrame(cd_rows)
    cd.to_csv(OUT / "cross_drop.csv", index=False)
    md = ["Per-class accuracy lost under domain shift: (trained on the test set's own dataset) minus "
          "(trained on another dataset), averaged over the two other training sets. Largest drops:\n"]
    for s in head:
        for eds in DATASETS:
            g = cd[(cd.system == s) & (cd.eval_ds == eds)].groupby("class")[["drop", "acc_cross"]].mean()
            g = g.sort_values("drop", ascending=False)
            md.append(f"- {pretty(s)}, tested on {NAMES[eds]}: mean drop {100 * g['drop'].mean():.1f} pts; worst "
                      + ", ".join(f"{CHARS[k]} ({ROMAN[k]}) −{100 * r['drop']:.0f} → {100 * r.acc_cross:.0f}%"
                                  for k, r in g.iloc[:5].iterrows()))
    (OUT / "cross_drop.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    figures(data, te, pairs, pc, systems, head)
    for f in ("top_pairs.md", "agreement.md", "cross_drop.md"):
        print("\n" + (OUT / f).read_text(encoding="utf-8"))


def figures(data, te, pairs, pc, systems, head) -> None:
    fp = bangla_font()
    figdir = ROOT / "notes" / "figures"
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"

    # most-confused pairs, ranked by mean rate over the headline systems and the three datasets
    allp = pd.concat([pairs[(s, ds)].assign(system=s, dataset=ds) for s in head for ds in DATASETS])
    rank = allp.groupby(["a", "b"]).rate.mean().sort_values(ascending=False).iloc[:8]
    n_img = 4
    fig = plt.figure(figsize=(11, 1.25 * len(rank) + 0.6))
    gs = fig.add_gridspec(len(rank), 2 * n_img + 2, width_ratios=[1.6] + [1] * n_img + [0.25] + [1] * n_img,
                          wspace=0.06, hspace=0.25)
    rng = np.random.default_rng(0)
    for row, ((a, b), r) in enumerate(rank.items()):
        a, b = int(a), int(b)
        ax = fig.add_subplot(gs[row, 0])
        ax.axis("off")
        per = allp[(allp.a == a) & (allp.b == b)].groupby("dataset").rate.mean()
        ax.text(0, 0.62, f"{CHARS[a]}  –  {CHARS[b]}", fontproperties=fp, fontsize=20, color=ink, va="center")
        ax.text(0, 0.12, f"{ROMAN[a]} / {ROMAN[b]}\n" + "  ".join(f"{NAMES[d][:2]} {100 * per[d]:.1f}%"
                                                                    for d in DATASETS),
                fontsize=7.5, color=muted, va="center")
        for side, k in enumerate((a, b)):
            ds = DATASETS[0]   # BanglaLekha test images (scans, white-on-black)
            idx = te[ds][data[ds]["labels"][te[ds]] == k]
            for j, i in enumerate(rng.choice(idx, n_img, replace=False)):
                axi = fig.add_subplot(gs[row, 1 + j + side * (n_img + 1)])
                axi.imshow(data[ds]["images"][i], cmap="gray", vmin=0, vmax=255)
                axi.set_xticks([])
                axi.set_yticks([])
                for sp in axi.spines.values():
                    sp.set_visible(False)
    fig.suptitle("Most-confused character pairs (mean confusion rate over "
                 + ", ".join(pretty(s) for s in head) + "; BL/Ek/AI = per dataset).  "
                 "Images: BanglaLekha test set", fontsize=9, color=ink, y=0.995)
    fig.savefig(figdir / "confusion_pairs.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # per-class error rate: one row per dataset, classes on x, each system a gray dot, headline systems marked
    fig, axes = plt.subplots(len(DATASETS), 1, figsize=(12, 2.4 * len(DATASETS)), sharex=True)
    style = {"mae_b16": ("#ee7fac", "X"), "siglip_b16": ("#f2a600", "P"), "cnn_scratch": ("#191919", "h")}
    extra = [("#257de0", "o"), ("#00b894", "v")]   # best full FT, best LoRA (categorical slots 1 and 3)
    for s in head:
        if s not in style:
            style[s] = extra.pop(0)
    for ax, ds in zip(axes, DATASETS):
        sub = pc[pc.dataset == ds]
        for s in systems:
            e = 100 * (1 - sub[sub.system == s].sort_values("class").acc.to_numpy())
            if s in head:
                c, m = style[s]
                ax.plot(range(50), e, ls="none", marker=m, ms=6, color=c, mec="white", mew=0.8, label=pretty(s),
                        zorder=3)
            else:
                ax.plot(range(50), e, ls="none", marker="o", ms=3, color="#bfbfbf", zorder=2,
                        label="other systems" if s == systems[0] else None)
        ax.set_ylabel(f"{NAMES[ds]}\nerror (%)", fontsize=9, color=muted)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bfbfbf")
        ax.tick_params(colors=muted, labelsize=8)
        ax.set_ylim(bottom=0)
    axes[-1].set_xticks(range(50))
    axes[-1].set_xticklabels(CHARS, fontproperties=fp, fontsize=11)
    axes[-1].axvline(10.5, color="#bfbfbf", lw=0.8, ls=":")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Per-class test error, full training data (vowels left of the dotted line, consonants right)",
                 fontsize=10.5, color=ink, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(figdir / "per_class_error.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", figdir / "confusion_pairs.png", figdir / "per_class_error.png")


if __name__ == "__main__":
    main()
