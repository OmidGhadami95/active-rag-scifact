"""Draw the README figures from the recorded evidence files (CPU only).

Usage (from the code/ directory):
    python plot_results.py --out ../figures

Every plotted value is read from evidence/*.json or recomputed from the
recorded paired predictions in evidence/observed_final.json (same seeds as
analyze_export.py). Nothing is simulated.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_export import score

HERE = Path(__file__).resolve().parent
NAMES = {"no_retrieval": "No Retrieval", "standard_rag": "Standard RAG", "active_rag": "Active RAG"}
MODES = tuple(NAMES)
COLORS = {"no_retrieval": "#f47230", "standard_rag": "#257de0", "active_rag": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
LABEL_NAMES = ("Support", "Contradict", "NEI")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load(name):
    return json.loads((HERE / "evidence" / name).read_text(encoding="utf-8"))


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.5, color=INK)


def fig_quality_vs_cost(ev, out):
    s, t = ev["summary"], ev["timing"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    x = np.arange(2)
    w = 0.26
    for i, m in enumerate(MODES):
        vals = [s[m]["accuracy"], s[m]["macro_f1"]]
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, w, color=COLORS[m], label=NAMES[m])
        bar_labels(ax, bars, "{:.3f}")
    ax.set_xticks(x, ["Accuracy", "Macro-F1"])
    ax.set_ylim(0, 0.85)
    ax.grid(axis="x", visible=False)
    ax.set_title("Quality on 300 SciFact dev claims", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.5)

    ax = axes[1]
    for m in MODES:
        sec, f1 = t[m]["mean_seconds"], s[m]["macro_f1"]
        ax.scatter(sec, f1, s=90, color=COLORS[m], edgecolor="white", linewidth=2, zorder=3)
        calls = s[m]["retrieval_count"]
        ax.annotate(f"{NAMES[m]}\n{calls}/300 retrievals", (sec, f1), xytext=(10, -4),
                    textcoords="offset points", fontsize=8.5, va="center")
    rc = ev["random_control"]
    sec = t["active_rag"]["mean_seconds"] - 0.12  # nudged left so it does not hide the gate point
    ax.errorbar(sec, rc["mean"], yerr=[[rc["mean"] - rc["central95"][0]], [rc["central95"][1] - rc["mean"]]],
                fmt="D", ms=5, color=INK2, capsize=4, zorder=2)
    ax.annotate("random gate, same #calls (offline\nreplay, not timed; mean + 95% range)", (sec, rc["central95"][0]), xytext=(0, -6),
                textcoords="offset points", fontsize=8, color=INK2, va="top", ha="center")
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0.35, 0.75)
    ax.set_xlabel("Mean wall-clock seconds per claim (4x V100, batch 1)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Quality vs. latency trade-off", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig1_quality_vs_cost.png")
    plt.close(fig)


def fig_per_label(ev, out):
    s = ev["summary"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(3)
    w = 0.26
    for i, m in enumerate(MODES):
        vals = [s[m]["per_class_f1"][lab] for lab in LABELS]
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, w, color=COLORS[m], label=NAMES[m])
        bar_labels(ax, bars, "{:.2f}")
    ax.set_xticks(x, LABEL_NAMES)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("F1")
    ax.grid(axis="x", visible=False)
    ax.set_title("Per-label F1 (dev, n = 124 / 64 / 112)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "fig2_per_label_f1.png")
    plt.close(fig)


def fig_calibration(budgets, out):
    cal = budgets["calibration"]
    calls = np.array([c["retrieval_count"] for c in cal])
    f1 = np.array([c["macro_f1"] for c in cal])
    thr = [c["threshold"] for c in cal]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axvspan(-2, 30, color="#257de0", alpha=0.07, lw=0)
    ax.text(1, 0.735, "50% budget (<= 30 calls)", fontsize=8.5, color=INK2, va="top")
    ax.plot(calls, f1, color="#00b894", lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    sel = thr.index(0.995)
    ax.scatter(calls[sel], f1[sel], s=140, facecolor="none", edgecolor=INK, lw=1.5, zorder=4)
    ax.annotate("selected cutoff 0.995\n29 calls, macro-F1 0.651", (calls[sel], f1[sel]), xytext=(12, -28),
                textcoords="offset points", fontsize=8.5)
    ax.annotate("always retrieve", (calls[-1], f1[-1]), xytext=(-8, 8), textcoords="offset points",
                fontsize=8.5, ha="right", color=INK2)
    ax.set_xlim(-2, 63)
    ax.set_xlabel("Retrieval calls on 60 training calibration claims")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Confidence-cutoff sweep used to freeze the gate", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig3_calibration_sweep.png")
    plt.close(fig)


def fig_random_control(obs, ev, out):
    paired = np.array(list(obs["paired"]), dtype=int).reshape(-1, 5)
    y, b, r, a, gate = paired.T
    rng = np.random.default_rng(242)  # same seed and procedure as analyze_export.py
    vals = []
    for _ in range(1000):
        idx = rng.choice(len(y), int(gate.sum()), replace=False)
        p = b.copy()
        p[idx] = r[idx]
        vals.append(score(y, p)[0])
    vals = np.array(vals)
    assert np.isclose(vals.mean(), ev["random_control"]["mean"])
    active = ev["summary"]["active_rag"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(vals, bins=30, color="#c9c9c9", edgecolor="white", linewidth=1)
    ax.axvline(active, color="#00b894", lw=2)
    ax.text(active + 0.002, ax.get_ylim()[1] * 0.95,
            f"confidence gate\n{active:.3f}", color=INK, fontsize=8.5, va="top")
    ax.axvline(vals.mean(), color=INK2, lw=1.2, ls="--")
    ax.text(vals.mean() - 0.002, ax.get_ylim()[1] * 0.95, f"random mean\n{vals.mean():.3f}",
            color=INK2, fontsize=8.5, va="top", ha="right")
    ax.set_xlabel("Macro-F1 of 1,000 random gates with exactly 133 retrievals")
    ax.set_ylabel("Draws")
    ax.grid(axis="x", visible=False)
    frac = ev["random_control"]["fraction_at_least_active"]
    ax.set_title(f"Confidence gate vs. random routing ({frac:.1%} of random draws match or beat it)",
                 loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "fig4_random_control.png")
    plt.close(fig)


def fig_routing(ev, out):
    c = ev["case_counts"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    rows = [("Retrieval would fix a claim-only error", c["rescued"], c["missed_help"]),
            ("Retrieval would break a correct answer", c["hurt"], c["averted_harm"])]
    yy = np.arange(2)[::-1]
    for k, (yi, (lab, called, skipped)) in enumerate(zip(yy, rows)):
        ax.barh(yi, called, color="#00b894", height=0.5, edgecolor="white", linewidth=2,
                label="gate retrieved" if k == 0 else None)
        ax.barh(yi, skipped, left=called, color="#c9c9c9", height=0.5, edgecolor="white", linewidth=2,
                label="gate skipped" if k == 0 else None)
        ax.text(called / 2, yi, str(called), ha="center", va="center", fontsize=9)
        ax.text(called + skipped / 2, yi, str(skipped), ha="center", va="center", fontsize=9)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.set_yticks(yy, [r[0] for r in rows])
    ax.set_xlabel("Development claims")
    ax.grid(axis="y", visible=False)
    ax.set_title("Where retrieval changes the answer, and what the gate did", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig5_routing_outcomes.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ev, obs, budgets = load("final_evidence.json"), load("observed_final.json"), load("module5_budgets.json")
    fig_quality_vs_cost(ev, args.out)
    fig_per_label(ev, args.out)
    fig_calibration(budgets, args.out)
    fig_random_control(obs, ev, args.out)
    fig_routing(ev, args.out)
    print("wrote figures to", args.out)
