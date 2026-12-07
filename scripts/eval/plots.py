import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#2a6fdb", "#e4572e", "#29a36a", "#f2a541", "#7b4fd6", "#1fb5c9", "#d6457b", "#7f8c8d", "#8a6d3b"]


def load(out):
    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    data = np.load(out / "results.npz")
    return meta, {m: {k.split("/", 1)[1]: data[k] for k in data.files if k.startswith(m + "/")}
                  for m in meta["methods"]}


def style(meta):
    colors = {m: ("#111111" if m == "policy" else PALETTE[i % len(PALETTE)]) for i, m in enumerate(meta["methods"])}
    widths = {m: (3.0 if m == "policy" else 1.6) for m in meta["methods"]}
    return colors, widths


def band(ax, t, curve, color, width, label):
    mean = curve.mean(1)
    lo, hi = np.percentile(curve, 25, axis=1), np.percentile(curve, 75, axis=1)
    ax.plot(t, mean, color=color, lw=width, label=label)
    ax.fill_between(t, lo, hi, color=color, alpha=0.08, lw=0)


def curves(meta, res, out):
    colors, widths = style(meta)
    t = (np.arange(meta["steps"]) + 1) * meta["dt"]
    panels = [
        ("coverage", "Area covered (fraction of sections)", lambda r: r["curve/coverage"]),
        ("zones", "Fire spots reached (fraction)",
         lambda r: r["curve/zones_reached"] / np.maximum(r["curve/zones"], 1)),
        ("burning", "Cells burning now", lambda r: r["curve/burning"]),
        ("burned", "Forest cells burned (cumulative)", lambda r: r["curve/burned"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for ax, (_, title, fn) in zip(axes.flat, panels):
        for m in meta["methods"]:
            band(ax, t, fn(res[m]), colors[m], widths[m], meta["labels"].get(m, m))
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Policy vs classical navigation over time ({meta['backend']}, mean and interquartile band)")
    fig.tight_layout()
    fig.savefig(out / "time_vs_coverage.png", dpi=140)
    plt.close(fig)


def cdf(meta, res, out):
    colors, widths = style(meta)
    horizon = meta["steps"] * meta["dt"]
    t = np.linspace(0, horizon, 300)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for m in meta["methods"]:
        r = res[m]
        for ax, done, when in ((axes[0], r["final/all_reached"], r["final/time_all_reached"]),
                               (axes[1], r["final/fire_out"], r["final/time_fire_out"])):
            hit = np.where(done > 0.5, when, np.inf)
            ax.plot(t, (hit[None] <= t[:, None]).mean(1), color=colors[m], lw=widths[m],
                    label=meta["labels"].get(m, m))
    axes[0].set_title("Forests where every fire spot was reached by time t")
    axes[1].set_title("Forests where the fire is fully contained by time t")
    for ax in axes:
        ax.set_xlabel("time [s]")
        ax.set_ylabel("fraction of forests")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "time_to_reach_all.png", dpi=140)
    plt.close(fig)


def summary(meta, res, out):
    colors, _ = style(meta)
    horizon = meta["steps"] * meta["dt"]
    rows = []
    for m in meta["methods"]:
        r = res[m]
        rows.append({
            "method": m,
            "label": meta["labels"].get(m, m),
            "spots_reached": float(r["final/zones_reached"].mean()),
            "spots": float(r["final/zones"].mean()),
            "all_reached_pct": float(100 * r["final/all_reached"].mean()),
            "time_all_reached_s": float(np.where(r["final/all_reached"] > 0.5, r["final/time_all_reached"],
                                                 horizon).mean()),
            "reach_latency_s": float(r["final/reach_latency"].mean()),
            "contained_pct": float(100 * r["final/fire_out"].mean()),
            "time_contained_s": float(np.where(r["final/fire_out"] > 0.5, r["final/time_fire_out"], horizon).mean()),
            "burned_cells": float(r["final/burned"].mean()),
            "coverage_pct": float(100 * r["final/coverage"].mean()),
            "collisions": float(r["final/collisions"].mean()),
        })
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| method | spots reached | all reached | time to reach all [s] | mean reach latency [s] | contained | "
             "time to contain [s] | burned cells | coverage | collisions |", "|" + "---|" * 10]
    for r in sorted(rows, key=lambda r: r["time_all_reached_s"]):
        lines.append(f"| {r['label']} | {r['spots_reached']:.2f}/{r['spots']:.2f} | {r['all_reached_pct']:.0f}% | "
                     f"{r['time_all_reached_s']:.1f} | {r['reach_latency_s']:.1f} | {r['contained_pct']:.0f}% | "
                     f"{r['time_contained_s']:.1f} | {r['burned_cells']:.0f} | {r['coverage_pct']:.0f}% | "
                     f"{r['collisions']:.1f} |")
    note = (f"\n{meta['backend']}, {meta['num_envs']} forests, {horizon:.0f} s horizon, seed {meta['seed']}. "
            "Unfinished forests count as the full horizon.\n")
    (out / "summary.md").write_text("\n".join(lines) + note)

    bars = [("time_all_reached_s", "Time to reach all fire spots [s]"),
            ("time_contained_s", "Time to contain the fire [s]"),
            ("burned_cells", "Forest cells burned"),
            ("collisions", "Tree collisions per episode")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    order = sorted(rows, key=lambda r: r["time_all_reached_s"])
    for ax, (key, title) in zip(axes, bars):
        ax.barh([r["label"] for r in order], [r[key] for r in order], color=[colors[r["method"]] for r in order])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(out / "summary_bars.png", dpi=140)
    plt.close(fig)
    return rows


def newest_convergence():
    found = glob.glob(os.path.join("logs", "skrl", "**", "convergence.csv"), recursive=True)
    return max(found, key=os.path.getmtime) if found else None


def convergence(rows, out, path=None):
    path = path or newest_convergence()
    if not path or not os.path.exists(path):
        print("[PLOTS] no convergence.csv found, skipping the training convergence graph")
        return
    with open(path) as f:
        data = list(csv.DictReader(f))
    if not data:
        return
    step = np.array([float(d["step"]) for d in data])

    def smooth(key):
        v = np.array([float(d[key]) for d in data])
        k = max(1, len(v) // 40)
        return np.convolve(np.pad(v, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    frac = smooth("zones_reached") / np.maximum(smooth("zones"), 1)
    panels = [("return", "Mean episode return", None),
              (None, "Fire spots reached (fraction)", ("spots_reached", "spots")),
              ("time_all_reached", "Time to reach all fire spots [s]", "time_all_reached_s"),
              ("burned", "Forest cells burned", "burned_cells")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for ax, (key, title, ref) in zip(axes.flat, panels):
        ax.plot(step, frac if key is None else smooth(key), color="#111111", lw=2.5, label="MAPPO during training")
        if ref is not None:
            for i, r in enumerate(x for x in rows if x["method"] != "policy"):
                val = r[ref[0]] / max(r[ref[1]], 1) if isinstance(ref, tuple) else r[ref]
                ax.axhline(val, color=PALETTE[i % len(PALETTE)], lw=1.2, ls="--", label=r["label"])
        ax.axvline(step[-1], color="#111111", lw=1, ls=":")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("environment steps (dotted line: training stopped at convergence)")
    axes[0, 1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Training convergence vs classical baselines ({Path(path).resolve().parent.name})")
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=140)
    plt.close(fig)


def make(out, convergence_csv=None):
    out = Path(out)
    meta, res = load(out)
    curves(meta, res, out)
    cdf(meta, res, out)
    rows = summary(meta, res, out)
    if convergence_csv:
        convergence(rows, out, convergence_csv)
    print((out / "summary.md").read_text())
    print(f"[PLOTS] graphs -> {out}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Graphs for a compare.py run.")
    p.add_argument("out")
    p.add_argument("--convergence", default=None, help="convergence.csv (default: newest under logs/skrl).")
    a = p.parse_args()
    make(a.out, a.convergence)
