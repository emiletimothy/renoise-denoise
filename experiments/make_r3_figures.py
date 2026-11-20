"""Figures for the r3 robotics rerun (results/robotics/r3b) -> results/figures/r3.

  longchunk_{lift,pusht}.png : success + paired delta vs reaction NFE
  budget_{lift,pusht}.png    : success + paired delta vs NFE/step budget

    /tmp/figenv2/bin/python -m experiments.make_r3_figures
"""

import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.r3_summarize import load, mean, se, paired

RESULTS = "results/robotics/r3b"
OUT = "results/figures/r3"

# arm tags: rd_sXX -> preservation s = XX/100; x for the longchunk
# figures is the mean reaction n_steps taken from the rows
LC_ARMS = ["replan", "rd_s20", "rd_s40", "rd_s60", "rd_s80", "rd_s100"]
BUDGETS = [7, 10, 20]
BUD_ARMS = ["replan", "rd_s20", "rd_s40", "rd_s60", "rd_s80"]


def arm_label(tag):
    if tag.startswith("rd_s"):
        return f"s={int(tag[4:]) / 100:g}"
    return tag


def reaction_x(rows, tag):
    """Mean reaction denoising steps for an arm, from the row data."""
    xs = []
    for r in rows:
        if r["arm"] != tag:
            continue
        for u in r.get("updates", []):
            if u.get("reaction"):
                xs.append(u["n_steps"])
    return mean(xs)


def binom_se(k, n):
    p = k / max(1, n)
    return (p * (1 - p) / max(1, n)) ** 0.5


def lc_fig(env):
    rows = load(RESULTS, "longchunk", env)
    nd = [r for r in rows if r["arm"] == "nodist_full"]
    key = "t_lift" if env == "lift" else "score"
    # paired diffs vs replan on `key`
    by = defaultdict(dict)
    for r in rows:
        by[r["seed"]][r["arm"]] = r
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    diffs_by_arm = {}
    for tag in LC_ARMS:
        lab = arm_label(tag)
        x = reaction_x(rows, tag) if tag != "replan" else 100.0
        rs = [r for r in rows if r["arm"] == tag]
        k, n = sum(r["success"] for r in rs), len(rs)
        ax1.errorbar(x, k / n, yerr=binom_se(k, n), fmt="o",
                     label=lab, capsize=3)
        diffs = [r[key] - by[r["seed"]]["replan"][key]
                 for r in rs if r[key] is not None and
                 by[r["seed"]].get("replan", {}).get(key) is not None]
        diffs_by_arm[tag] = diffs
        if diffs:
            ax2.errorbar(x, mean(diffs), yerr=se(diffs), fmt="o",
                         capsize=3, label=lab)
        ax2.annotate(lab, (x, mean(diffs) if diffs else 0),
                     textcoords="offset points", xytext=(6, 6),
                     fontsize=8)
        ax1.annotate(lab, (x, k / n), textcoords="offset points",
                     xytext=(6, 6), fontsize=8)
    if env == "lift":
        d100 = mean(diffs_by_arm["rd_s100"])
        d80 = mean(diffs_by_arm["rd_s80"])
        assert 20 < d100 < 30, f"rd_s100 paired t_lift diff {d100}"
        assert -1 <= d80 <= 4, f"rd_s80 paired t_lift diff {d80}"
    ax1.axhline(mean([r["success"] for r in nd]), ls="--", c="gray",
                label="nodist_full")
    ax1.set_xlabel("denoising steps at the reaction")
    ax1.set_ylabel("success rate")
    ax1.set_title(f"{env}: success vs reaction cost")
    ax2.axhline(0, ls=":", c="gray")
    ax2.set_xlabel("denoising steps at the reaction")
    ax2.set_ylabel("paired Δ vs replan" + (" (t_lift, steps)"
                                         if env == "lift"
                                         else " (score)"))
    ax2.set_title("paired difference vs replan")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, f"longchunk_{env}.png")
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def budget_fig(env):
    rows = load(RESULTS, "budget", env)
    van = [r for r in rows if r["arm"] == "vanilla"]
    key = "t_lift" if env == "lift" else "score"
    by = defaultdict(dict)
    for r in rows:
        if r["budget"] is None:
            continue
        by[(r["budget"], r["seed"])][r["arm"]] = r
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    diff_means = {}
    for tag in BUD_ARMS:
        lab = arm_label(tag)
        xs, ys, es, dm, de = [], [], [], [], []
        for b in BUDGETS:
            rs = [r for (bb, _), arm_map in by.items() if bb == b
                  for r in [arm_map[tag]] if tag in arm_map]
            k, n = sum(r["success"] for r in rs), len(rs)
            xs.append(b)
            ys.append(k / n)
            es.append(binom_se(k, n))
            diffs = [arm_map[tag][key] - arm_map["replan"][key]
                     for (_, _), arm_map in by.items()
                     if tag in arm_map and "replan" in arm_map
                     and arm_map[tag].get("budget") == b
                     and arm_map[tag][key] is not None
                     and arm_map["replan"][key] is not None]
            dm.append(mean(diffs))
            de.append(se(diffs))
        diff_means[tag] = dm
        ax1.errorbar(xs, ys, yerr=es, marker="o", label=lab, capsize=3)
        ax2.errorbar(xs, dm, yerr=de, marker="o", label=lab, capsize=3)
    if env == "lift":
        # rd_s80 (s=0.8) must be the largest positive t_lift diff
        assert max(dm2 for t2, dm2 in diff_means.items()
                   if t2 != "rd_s80" for dm2 in dm2) < \
            min(diff_means["rd_s80"]) and \
            all(40 < d < 70 for d in diff_means["rd_s80"]), \
            f"rd_s80 diffs {diff_means['rd_s80']} not dominant"
    ax1.axhline(mean([r["success"] for r in van]), ls="--", c="gray",
                label="vanilla")
    ax2.axhline(0, ls=":", c="gray")
    for ax in (ax1, ax2):
        ax.set_xlabel("budget B (denoising steps per env step)")
        ax.set_xticks(BUDGETS)
        ax.legend(fontsize=8)
    ax1.set_ylabel("success rate")
    ax1.set_title(f"{env}: success vs compute budget")
    ax2.set_ylabel("paired Δ vs replan" + (" (t_lift, steps)"
                                         if env == "lift"
                                         else " (score)"))
    ax2.set_title("paired difference vs replan")
    fig.tight_layout()
    p = os.path.join(OUT, f"budget_{env}.png")
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    for env in ("lift", "pusht"):
        print(lc_fig(env))
        print(budget_fig(env))


if __name__ == "__main__":
    main()
