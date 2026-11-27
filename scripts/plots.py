"""Tables (markdown + LaTeX) and figures from evaluate.py output.

usage: python scripts/plots.py --csv results/main.csv"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import RESULTS

COLORS = {"B1": "#257de0", "B2": "#f47230", "A1": "#00b894", "A2": "#f2a600", "A2su2": "#ee7fac",
          "Oracle": "#9c9c9c"}
ORDER = ["B1", "B2", "A1", "A2", "A2su2", "Oracle"]
LABEL = {"A2su2": "A2-tuned", "A1:models/abl_mlp.pt": "A1, MLP encoder", "A1:models/abl_nopartner.pt": "A1, no partner",
         "A1:models/abl_nowrench.pt": "A1, no wrench", "A1:models/abl_k8.pt": "A1, k=8", "A1#1": "A1, M=1",
         "A1#3": "A1, M=3"}   # spread-only gate, u0 = 2 (chosen on tuning seeds 500+)
METRICS = [("tilt_rms", "Tilt RMS [deg]"), ("tilt_peak", "Tilt peak [deg]"), ("pos_rms", "Pos. RMS [mm]"),
           ("fint_rms", "Int. force RMS [N]"), ("fint_peak", "Int. force peak [N]"),
           ("sat", "Sat. events"), ("lat_ms", "Latency [ms]")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999", "axes.labelcolor": "#191919", "xtick.color": "#666",
                     "ytick.color": "#666", "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
                     "legend.frameon": False, "figure.dpi": 150})


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def tables(df, out):
    meths = [m for m in ORDER if m in df.method.unique()] + sorted(set(df.method) - set(ORDER))
    md, tex = [], []
    for sc in sorted(df.scenario.unique()):
        d = df[df.scenario == sc]
        cols = list(METRICS) + ([("settle_s", "Settle [s]"), ("step_ss_mm", "SS err after step [mm]")] if sc == "S2" else [])
        cols += [("p95_pos", "Pos. err p95 over seeds [mm]")]
        md.append(f"\n### {sc}\n\n| Method | " + " | ".join(c[1] for c in cols) + " |")
        md.append("|---" * (len(cols) + 1) + "|")
        tex.append(f"% {sc}\n" + " & ".join(["Method"] + [c[1] for c in cols]) + r" \\ \hline")
        for m in meths:
            dm = d[d.method == m]
            if not len(dm):
                continue
            cells = []
            for c, _ in cols:
                if c == "p95_pos":
                    cells.append(f"{np.percentile(dm.pos_rms, 95):.2f}")
                    continue
                mu, h = ci(dm[c])
                cells.append(f"{mu:.2f} ± {h:.2f}")
            fails = int(dm.failed.sum())
            name = LABEL.get(m, m) + (f" ({fails} fail)" if fails else "")
            md.append(f"| {name} | " + " | ".join(cells) + " |")
            tex.append(" & ".join([name] + [c.replace("±", r"$\pm$") for c in cells]) + r" \\")
    open(out + ".md", "w").write("\n".join(md) + "\n")
    open(out + ".tex", "w").write("\n".join(tex) + "\n")


def bars(df, out):
    meths = [m for m in ORDER if m in df.method.unique()]
    scs = sorted(df.scenario.unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for ax, (met, lab) in zip(axes, [("fint_rms", "Internal force RMS [N]"), ("pos_rms", "Box position RMS [mm]"),
                                     ("tilt_rms", "Box tilt RMS [deg]")]):
        w = 0.8 / len(meths)
        for j, m in enumerate(meths):
            mus, hs = zip(*[ci(df[(df.scenario == s) & (df.method == m)][met]) for s in scs])
            x = np.arange(len(scs)) + (j - (len(meths) - 1) / 2) * w
            ax.bar(x, mus, w * 0.9, yerr=hs, color=COLORS.get(m, "#444"), label=LABEL.get(m, m),
                   error_kw=dict(lw=0.6, capsize=1.5, ecolor="#333"))
        ax.set_xticks(range(len(scs))); ax.set_xticklabels(scs); ax.set_ylabel(lab)
        ax.set_yscale("log"); ax.grid(axis="y")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=len(meths), loc="upper center", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(out + ".pdf"); fig.savefig(out + ".png"); plt.close(fig)


def traces(tr_path, out):
    T = np.load(tr_path, allow_pickle=True).item()
    def get(sc, m, seed=0):
        return T.get(f"{sc}|{seed}|{m}")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1))
    ax = axes[0]
    for m in ORDER:
        d = get("S2", m)
        if d is not None:
            ax.plot(d["t"], d["pos_err"], color=COLORS[m], lw=1.2, label=LABEL.get(m, m))
    ax.axvline(3.0, color="#999", lw=0.6, ls="--"); ax.set_xlim(2.5, 4.5)
    ax.set_xlabel("t [s]"); ax.set_ylabel("Box pos. error [mm]"); ax.set_title("S2 payload step 0.5→2.5 kg", fontsize=8)
    ax.legend(fontsize=6); ax.grid()
    ax = axes[1]
    for m in ORDER:
        d = get("S3", m)
        if d is not None:
            ax.plot(d["t"], d["f_int"], color=COLORS[m], lw=1.2, label=LABEL.get(m, m))
    ax.set_xlabel("t [s]"); ax.set_ylabel("Internal force [N]"); ax.set_title("S3 base-transform error", fontsize=8); ax.grid()
    ax = axes[2]
    for m in ["B1", "A1", "A2", "A2su2"]:
        d = get("S6", m)
        if d is not None:
            ax.plot(d["t"], d["pos_err"], color=COLORS[m], lw=1.2, label=LABEL.get(m, m))
    ax.set_xlabel("t [s]"); ax.set_ylabel("Box pos. error [mm]")
    ax.set_title("S6 far out-of-distribution", fontsize=8); ax.legend(fontsize=6); ax.grid()
    fig.tight_layout(); fig.savefig(out + ".pdf"); fig.savefig(out + ".png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=f"{RESULTS}/main.csv")
    ap.add_argument("--extra", nargs="*", default=[], help="more CSVs (and their _traces.npy) to merge")
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in [a.csv] + a.extra], ignore_index=True)
    base = a.csv[:-4]
    tables(df, base + "_table")
    bars(df, base + "_bars")
    T = {}
    for f in [a.csv] + a.extra:
        tp = f[:-4] + "_traces.npy"
        if os.path.exists(tp):
            T.update(np.load(tp, allow_pickle=True).item())
    if T:
        np.save(base + "_alltraces.npy", T, allow_pickle=True)
        traces(base + "_alltraces.npy", base + "_traces")
    print(open(base + "_table.md").read())
