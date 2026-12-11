import ast
import csv
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLASSICAL = ROOT / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm/classical.py"
COLUMNS = [
    ("zones_reached", "fire spots reached", "{:.0f}"),
    ("zones", "fire spots", "{:.0f}"),
    ("time_all_reached", "all reached at s", "{:.1f}"),
    ("fire_out", "fire out", "{:.0f}"),
    ("time_fire_out", "fire out at s", "{:.1f}"),
    ("burned", "cells burned", "{:.0f}"),
    ("burning", "still burning", "{:.0f}"),
    ("coverage", "area searched %", "{:.0%}"),
    ("collisions", "collisions", "{:.0f}"),
    ("ugv_speed", "Carter speed m/s", "{:.2f}"),
    ("loc_error", "Carter pose error m", "{:.2f}"),
    ("map_known", "map known %", "{:.0%}"),
    ("map_trunk_cells_found", "trunks mapped %", "{:.0%}"),
    ("stuck_calls", "help calls", "{:.0f}"),
    ("wall_s", "wall s", "{:.0f}"),
]


def labels() -> dict:
    tree = ast.parse(CLASSICAL.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "METHODS" for t in node.targets):
            return {"policy": "Learned MAPPO policy", "random": "Random actions", **ast.literal_eval(node.value)}
    return {"policy": "Learned MAPPO policy"}


def load(results: str) -> list[dict]:
    rows = []
    for path in glob.glob(os.path.join(results, "pegasus_*.json")):
        with open(path) as fh:
            rows.append(json.load(fh))
    order = ["policy", *labels()]
    rows.sort(key=lambda r: (order.index(r["method"]) if r["method"] in order else len(order), r["method"]))
    return rows


def cell(row: dict, key: str, fmt: str) -> str:
    return fmt.format(row[key]) if isinstance(row.get(key), (int, float)) else "-"


def write(results: str) -> list[dict]:
    rows = load(results)
    if not rows:
        print(f"[TABLE] no pegasus_*.json in {results}")
        return rows
    names = labels()
    head = ["method", *[title for _, title, _ in COLUMNS]]
    with open(os.path.join(results, "pegasus_comparison.csv"), "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["method", "label", *[key for key, _, _ in COLUMNS]])
        for r in rows:
            out.writerow([r["method"], names.get(r["method"], r["method"]), *[r.get(k, "") for k, _, _ in COLUMNS]])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([names.get(r["method"], r["method"]),
                                         *[cell(r, k, f) for k, _, f in COLUMNS]]) + " |")
    seeds = sorted({r.get("seed") for r in rows})
    text = (f"Isaac Sim 6.2 + Pegasus, one forest per method (seed {', '.join(map(str, seeds))}), "
            f"same fires and start for every method.\n\n" + "\n".join(lines) + "\n")
    Path(results, "pegasus_comparison.md").write_text(text)
    print(text)
    plot(results, rows, names)
    return rows


def plot(results: str, rows: list[dict], names: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[TABLE] matplotlib missing, no chart")
        return
    keys = [("burned", "cells burned (lower is better)"), ("zones_reached", "fire spots reached"),
            ("time_all_reached", "time to reach all spots, s"), ("collisions", "collisions")]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.5))
    methods = [r["method"] for r in rows]
    colors = ["#d95f02" if m == "policy" else "#4a78b5" for m in methods]
    for ax, (key, title) in zip(axes, keys):
        ax.barh(methods, [float(r.get(key, 0.0)) for r in rows], color=colors)
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
    fig.suptitle("Isaac Sim 6.2 + Pegasus: learned policy (orange) vs classical planners")
    fig.tight_layout()
    fig.savefig(os.path.join(results, "pegasus_comparison.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    write(sys.argv[1] if len(sys.argv) > 1 else "logs/pegasus")
