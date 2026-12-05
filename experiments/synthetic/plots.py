"""Figures for the synthetic mechanism study (reads results/synthetic/summary.json).

Static print figures (PDF + PNG). Colour: eta is ordinal -> one sequential blue
ramp (light = small eta); intervention arm type is categorical -> fixed slots
blue / orange / aqua, always with direct labels (contrast WARN relief).
Every figure is titled "synthetic bandit" so the label travels with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
import os  # noqa: E402

RES = Path(os.environ.get("DPAD_SYN_OUT", ROOT / "results" / "synthetic"))
FIG = Path(os.environ.get("DPAD_SYN_FIG", ROOT / "paper" / "figures"))
SEQ = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]          # blue 250/400/550/700
CAT = {"targeted": "#257de0", "random": "#f47230", "all": "#00b894"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def profiles(res):
    etas = res["etas"]
    K = res["K"]
    ks = list(range(1, K + 1))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), layout="constrained")
    panels = [("A", "alignment $A_k=\\cos(d_k, g_k)$", (-1, 1)),
              ("A_true", "oracle $\\cos(d_k, \\nabla_a r)$", (-1, 1)),
              ("logR", "dominance $\\log R_k$", None)]
    for ax, (key, title, ylim) in zip(axes, panels):
        for c, eta in zip(SEQ, etas):
            ax.plot(ks, res["profiles"][f"eta{eta:g}"][key], color=c, lw=2, marker="o", ms=4,
                    label=f"$\\eta$={eta:g}")
        ax.set_title(title, color=TXT, fontsize=9)
        ax.set_xlabel("noise level $k$ (K = noisiest)")
        ax.set_xticks(ks)
        if ylim:
            ax.set_ylim(*ylim)
            ax.axhline(0, color=TXT2, lw=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside right center", fontsize=8)
    fig.suptitle("Synthetic bandit (exploratory): mean DPAD profile on held-out seeds", color=TXT, fontsize=9)
    return fig


def interventions(res):
    # Fixed margins (no constrained layout) so label positions computed after draw stay valid.
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    fig.subplots_adjust(left=0.15, right=0.78, bottom=0.15, top=0.84)
    pts = []
    for name, v in res["S4_H3"].items():
        kind, lam = name.split("_l")
        x, y = v["delta_e"], v["delta_r_true"]
        ax.errorbar(x["mean"], y["mean"], xerr=[[x["mean"] - x["ci_lo"]], [x["ci_hi"] - x["mean"]]],
                    yerr=[[y["mean"] - y["ci_lo"]], [y["ci_hi"] - y["mean"]]], fmt="o" if lam == "0.5" else "s",
                    color=CAT[kind], ms=8, mec="white", mew=1.5, elinewidth=1.2, capsize=0)
        pts.append((x["mean"], y["mean"], f"{kind}, $\\lambda$={lam}"))
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.axvline(0, color=TXT2, lw=0.8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    _repel_labels(fig, ax, pts)
    ax.set_xlabel("$\\Delta$ over-estimation $e$ vs. no intervention")
    ax.set_ylabel("$\\Delta$ true reward vs. no intervention")
    flagged = ",".join(map(str, res["flagged_levels"]))
    ax.set_title(f"Synthetic bandit (exploratory): level-selective intervention\nflagged levels {{{flagged}}}, 95% CI",
                 color=TXT, fontsize=9)
    return fig


def _repel_labels(fig, ax, pts, min_gap_px=18):
    """Place labels right of each point; push vertically overlapping ones apart (display coords)."""
    fig.canvas.draw()
    disp = [ax.transData.transform((x, y)) for x, y, _ in pts]
    order = sorted(range(len(pts)), key=lambda i: disp[i][1])
    placed = []
    for i in order:
        px, py = disp[i]
        ly = py
        for (qx, qy) in placed:
            if abs(qx - px) < 120 and abs(ly - qy) < min_gap_px:
                ly = qy + min_gap_px
        placed.append((px, ly))
        dy_pt = (ly - py) * 72.0 / fig.dpi
        ax.annotate(pts[i][2], xy=(pts[i][0], pts[i][1]), xytext=(12, dy_pt), textcoords="offset points",
                    fontsize=8, color=TXT, va="center",
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6) if abs(ly - py) > 1 else None)


def importance(res):
    h2 = res["S3_H2_calibration"]
    K = res["K"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6), constrained_layout=True)
    ax.bar(range(1, K + 1), h2["importance"], color=SEQ[2], width=0.6)
    ax.set_xlabel("noise level $k$")
    ax.set_ylabel("drop-one $\\Delta$AUROC")
    ax.set_xticks(range(1, K + 1))
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.set_title(f"Synthetic bandit (calibration seed): level importance\n"
                 f"top-2 sum {h2['stat']:.3f} vs null q95 {h2['null_q95']:.3f}", color=TXT, fontsize=9)
    return fig


def main():
    res = json.loads((RES / "summary.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    for name, fn in (("synthetic_profiles", profiles), ("synthetic_intervention", interventions),
                     ("synthetic_importance", importance)):
        fig = fn(res)
        fig.savefig(FIG / f"{name}.pdf")
        fig.savefig(RES / f"{name}.png", dpi=200)
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
