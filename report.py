"""Print every simulation result quoted in Section 4 of the article, from the files in data/."""
import math
import os

import pandas as pd

import design_map
import design_sweeps
import random_tt

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
read = lambda s: pd.read_csv(os.path.join(DATA, "cells_%s.csv" % s), encoding="utf-8")


def crossing(x, y):
    """First upward crossing of 1/2, by linear interpolation."""
    for i in range(1, len(x)):
        if y[i - 1] < 0.5 <= y[i]:
            return x[i - 1] + (0.5 - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    return float("nan")


def theta50(df, col):
    df = df.sort_values("theta")
    return crossing(df["theta"].tolist(), (df[col] / df["n"]).tolist())


def curve_points(sweeps, mp):
    """theta50 for the recovery of all TT ranks: {(d, p, rule, mode): value}."""
    out = {}
    parts = [sweeps[sweeps["block"].isin(["P", "PH", "D"])], mp[mp["block"] == "B"]]
    for df in parts:
        for (d, p, mode), g in df.groupby(["d", "p", "mode"]):
            for rule, a, col in (("un", 1.0, "exact_r0"), ("a1", 1.0, "exact_rs"), ("a2", 2.0, "exact_rs")):
                out[(d, p, rule, mode)] = theta50(g[g["a"] == a], col)
    return out


def main():
    sw, mp, rt = read("sweeps"), read("map"), read("random_tt")

    print("Random TT signals inside the assumptions of Theorem 1")
    for _, c in rt[rt["block"].isin(["E1", "E2"])].iterrows():
        if c["role"] in ("i", "both") and not (c["role"] == "i" and c["a"] == 2):
            print("  d=%d p=%d       part (i) fails  %d / %d, bound %.1f%%" % (c["d"], c["p"], c["reach_r0"], c["n"], 100 * random_tt.bound_i(c["p"], c["t"])))
        if c["role"] in ("ii", "both"):
            print("  d=%d p=%d a=%g part (ii) fails %d / %d, bound %.1f%%" % (c["d"], c["p"], c["a"], c["n"] - c["hit_rstar"], c["n"], 100 * random_tt.bound_ii(c["t"])))

    print("Figure 1(a) and related detection points")
    for b, name in (("E3a", "strong neighbors"), ("E3c", "N(0,1) cores")):
        g = rt[rt["block"] == b]
        print("  %-16s theta50: r0 %.1f, r* (a=1) %.1f, r* (a=2) %.1f" % (name, theta50(g[g["a"] == 1], "hit_r0"), theta50(g[g["a"] == 1], "hit_rstar"), theta50(g[g["a"] == 2], "hit_rstar")))
    for _, c in rt[rt["block"] == "E3b"].iterrows():
        print("  p=40 theta=%g a=%g: r0 reaches the rank %d / %d, r* correct %.1f%%" % (c["theta"], c["a"], c["reach_r0"], c["n"], 100 * c["hit_rstar"] / c["n"]))

    print("Figure 1(b)")
    pt = curve_points(sw, mp)
    dev = []
    for d, ps in ((3, (10, 20, 40, 80, 160)), (4, (10, 14, 20, 28, 40))):
        for p in ps:
            pred = design_map.predicted_points(d, p)
            u, v = pt[(d, p, "un", "known")], pt[(d, p, "a1", "known")]
            dev += [abs(u / pred["un"] - 1), abs(v / pred["a1"] - 1)]
            print("  d=%d p=%-3d theta50: r0 %.2f, r* %.2f, ratio %.2f" % (d, p, u, v, u / v))
    print("  largest deviation from the curves: %.1f%%" % (100 * max(dev)))

    print("Figure 1(c), a=1")
    m = mp[(mp["block"] == "C1") & (mp["a"] == 1) & mp["theta"].between(22, 26)]
    f = lambda g, c: g[c] / g["n"]
    print("  theta 22-26: r0 correct at most %.1f%%; r* at least %.0f%% for S >= 70 and at most %.1f%% for S <= 40" % (
        100 * f(m, "hit_r0").max(), 100 * f(m[m["S"] >= 70], "hit_rs").min(), 100 * f(m[m["S"] <= 40], "hit_rs").max()))
    c2 = sw[(sw["block"] == "B") & (sw["config"] == "C2") & (sw["mode"] == "known")]
    print("  configuration 2 theta50: r0 %.1f, r* (a=1) %.1f, r* (a=2) %.1f" % (theta50(c2[c2["a"] == 1], "exact_r0"), theta50(c2[c2["a"] == 1], "exact_rs"), theta50(c2[c2["a"] == 2], "exact_rs")))

    print("Estimated sigma: change of theta50")
    for d, ps in ((4, (10, 14, 20, 28, 40)), (3, (10, 20))):
        r = [pt[(d, p, u, "est")] / pt[(d, p, u, "known")] - 1 for p in ps for u in ("un", "a1", "a2")]
        print("  d=%d: %.1f%% to %.1f%%" % (d, 100 * min(r), 100 * max(r)))

    print("Overestimation, Gaussian noise (replications with at least one overestimated rank)")
    for _, c in sw[sw["block"] == "A2"].iterrows():
        print("  %s a=%g sigma %-5s: r0 %d, r* %d of %d" % (c["config"], c["a"], c["mode"], c["over_r0"], c["over_rs"], c["n"]))
    t = design_sweeps.level_t(4)
    print("  bounds: r0 %.3f, r* %.3f" % (3 * math.exp(-t * t / 2), 6 * math.exp(-t * t / 2)))
    w = sw[(sw["block"] == "W") & (sw["config"] == "C0") & (sw["extra"] == 0) & (sw["mode"] == "known")]
    for _, c in w.iterrows():
        print("  X=0 a=%g: with the split %d, without %d of %d" % (c["a"], c["over_rp"], c["over_ns"], c["n"]))
    print("Overestimation by r* (a=1), X=0, other noises")
    g = sw[(sw["block"] == "N") & (sw["config"] == "C0") & (sw["mode"] == "known") & (sw["a"] == 1)]
    for _, c in g.iterrows():
        print("  %-10s %d of %d" % (c["noise"], c["over_rs"], c["n"]))


if __name__ == "__main__":
    main()
