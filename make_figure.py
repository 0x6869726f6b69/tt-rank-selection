"""Draw Figure 1 of the article from the files in data/ -> fig1.pdf (needs LaTeX; --no-tex avoids it)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

import design_map
import random_tt
import report

GREY, ORANGE, BLUE = "#8a8a8a", "#d95f1e", "#2b6ca3"
Z = 1.959963984540054


def wilson(x, n):
    p, den = x / n, 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return mid - half, mid + half


def ticks(axis, values):
    axis.set_major_locator(FixedLocator(values))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(ScalarFormatter())


def main():
    tex = "--no-tex" not in sys.argv
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})
    if tex:
        plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath,amssymb}"})
    bold = (lambda s: r"\textbf{(%s)}" % s) if tex else (lambda s: "(%s)" % s)
    sw, mp, rt = report.read("sweeps"), report.read("map"), report.read("random_tt")
    fig, (A, B, C) = plt.subplots(1, 3, figsize=(136 / 25.4, 51 / 25.4), layout="constrained")

    # (a) frequency of a correct rank for random TT signals
    g = rt[rt["block"] == "E3a"]
    for a, col, color, mk in ((1, "hit_r0", GREY, "s"), (1, "hit_rstar", ORANGE, "o"), (2, "hit_rstar", BLUE, "^")):
        q = g[g["a"] == a].sort_values("theta")
        y = (q[col] / q["n"]).to_numpy()
        lo, hi = wilson(q[col].to_numpy(), q["n"].to_numpy())
        A.errorbar(q["theta"], y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], color=color, marker=mk,
                   markersize=2.6, linewidth=0.8, clip_on=False)
    A.axhline(0.5, color="0.5", linewidth=0.5, linestyle=(0, (1, 2)), zorder=0)
    lo, hi = random_tt.half_edge(4, 20), random_tt.need_k(20, (1, 2, 3, 2, 1), 2, 2.0)
    A.set_xscale("log")
    A.set_xlim(5.5, 260)
    for x0, x1, s in ((5.5, lo, "(i)"), (hi, 260, "(ii)")):
        A.axvspan(x0, x1, color="0.88", linewidth=0, zorder=-1)
        A.text((x0 * x1) ** 0.5, 0.25, s, ha="center", va="center", fontsize=7)
    A.set_ylim(-0.03, 1.03)
    A.set_yticks([0, 0.5, 1])
    ticks(A.xaxis, [10, 20, 40, 100])
    A.set_xlabel(r"Weak-component strength $\theta$")
    A.set_ylabel(r"Frequency of correct $r_2$")
    A.set_title(bold("a") + r" $d=4$, $p=20$", loc="left")

    # (b) detection points and the approximation by the rank-one formula
    pt = report.curve_points(sw, mp)
    grid = np.geomspace(10, 160, 60)
    for d, ps, mk, fill in ((3, [10, 20, 40, 80, 160], "o", "white"), (4, [10, 14, 20, 28, 40], "s", None)):
        for rule, color in (("un", GREY), ("a1", ORANGE)):
            xs = grid[grid <= max(ps) * 1.001]
            B.plot(xs, [design_map.predicted_points(d, x)[rule] for x in xs], color=color, linewidth=0.9,
                   linestyle="--" if d == 3 else "-", zorder=1)
            B.plot(ps, [pt[(d, p, rule, "known")] for p in ps], linestyle="none", marker=mk, markersize=3.2,
                   markerfacecolor=fill or color, markeredgecolor=color, markeredgewidth=0.8, zorder=3)
    B.set_xscale("log")
    B.set_yscale("log")
    B.set_xlim(8.8, 182)
    B.set_ylim(10, 82)
    ticks(B.xaxis, [10, 20, 40, 80, 160])
    ticks(B.yaxis, [10, 20, 40, 80])
    B.set_xlabel(r"Mode size $p$")
    B.set_ylabel(r"Detection point $\theta_{50}$")
    B.set_title(bold("b") + r" $d=3,\,4$", loc="left")
    B.legend(handles=[Line2D([], [], color="0.2", marker="o", markerfacecolor="white", linestyle="--", markersize=3.2, linewidth=0.9, label=r"$d=3$"),
                      Line2D([], [], color="0.2", marker="s", linestyle="-", markersize=3.2, linewidth=0.9, label=r"$d=4$")],
             frameon=False, loc="lower right", handlelength=2.0, borderaxespad=0.2)

    # (c) map over the strengths of the weak and the strong components
    Ss, ths = design_map.MAP_S, [float(x) for x in range(8, 41, 2)]
    q = mp[(mp["block"] == "C1") & (mp["a"] == 1)]
    M = (q.assign(f=q["hit_rs"] / q["n"]).pivot(index="S", columns="theta", values="f")).reindex(index=Ss, columns=ths)
    im = C.imshow(np.ma.masked_invalid(M.to_numpy()), origin="lower", aspect="auto", cmap="Oranges", vmin=0, vmax=1,
                  extent=(7, 41, -0.5, len(Ss) - 0.5), interpolation="nearest")
    pr = design_map.predicted_points(4, 20)
    sc = np.interp(design_map.neighbour_point(20), Ss, range(len(Ss)))
    for xs, ys in (([pr["a1"]] * 2, [sc, len(Ss) - 0.5]), ([pr["a1"], pr["un"]], [sc, sc]), ([pr["un"]] * 2, [-0.5, sc])):
        C.plot(xs, ys, color="black", linewidth=1.0, linestyle="--")
    show = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 200.0]
    C.set_yticks([Ss.index(s) for s in show], ["%d" % s for s in show])
    C.set_xticks([10, 20, 30, 40])
    C.set_xlabel(r"Weak-component strength $\theta$")
    C.set_ylabel(r"Neighbor strength $S$")
    C.set_title(bold("c") + r" $\hat r^{\,*}$, $a=1$, $d=4$, $p=20$", loc="left")
    fig.colorbar(im, ax=C, fraction=0.06, pad=0.02, ticks=[0, 0.5, 1]).outline.set_linewidth(0.4)

    fig.legend(handles=[Line2D([], [], color=c, marker=m, linestyle="none", markersize=3.6, label=s) for c, m, s in
                        ((GREY, "s", r"$\hat r^{\,0}$ (no projection)"), (ORANGE, "o", r"$\hat r^{\,*}$ (projection, $a=1$)"),
                         (BLUE, "^", r"$\hat r^{\,*}$ (projection, $a=2$)"))],
               loc="outside upper left", ncol=3, frameon=False, columnspacing=1.4, handletextpad=0.3)
    fig.savefig("fig1.pdf")


if __name__ == "__main__":
    main()
