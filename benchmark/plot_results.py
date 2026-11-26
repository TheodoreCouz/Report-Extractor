"""Compare the fine-tuned models and zero-shot GLiNER from benchmark/results/*.json.

    python benchmark/plot_results.py   ->  benchmark/results/results.png / .pdf

Systems are found from the results file prefix (data.SYSTEMS); missing ones are skipped.
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from data import ROOT, SYSTEMS, system_of

RESULTS_DIR = ROOT / "benchmark" / "results"

# Validated categorical slots (light surface); the colour follows the system, never its rank.
SURFACE = "#fcfcfb"
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"camembert-bio": "#2a78d6", "gliner": "#eb6834", "doctobert": "#1baf7a", "transbert": "#eda100",
          "finemed": "#8a5cc7", "rntc-gliner2": "#d4498c", "doctomodernbert": "#0e8a8a"}


def label(key: str, n_runs: int) -> str:
    return SYSTEMS[key] + (f" (mean ± sd, {n_runs} seeds)" if n_runs > 1 else "")


BENCH_LABELS = {
    "deft2021": "DEFT2021\nclinical cases",
    "quaero_emea": "QUAERO EMEA\ndrug leaflets",
    "quaero_medline": "QUAERO MEDLINE\narticle titles",
}
DEFT_TYPE_LABELS = {
    "sosy": "signe/symptôme", "examen": "examen", "traitement": "traitement", "substance": "substance",
    "moment": "moment", "pathologie": "pathologie", "anatomie": "anatomie", "valeur": "valeur",
    "duree": "durée", "dose": "dose", "date": "date", "frequence": "fréquence", "mode": "mode",
}


def load() -> dict:
    runs = defaultdict(list)
    for path in RESULTS_DIR.glob("*.json"):
        r = json.loads(path.read_text())
        runs[(system_of(path), r["benchmark"])].append(r)
    return runs


def mean_sd(values: list[float]) -> tuple[float, float]:
    vals = [100 * v for v in values]
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, length=0)
    ax.set_axisbelow(True)


def main() -> None:
    runs = load()
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 7.5), gridspec_kw={"width_ratios": [1, 1.35]}, facecolor=SURFACE
    )

    benches = list(BENCH_LABELS)
    systems = [k for k in SYSTEMS if any((k, b) in runs for b in benches)]
    n_runs = {k: max(len(runs.get((k, b), [])) for b in benches) for k in systems}

    # (a) overall strict micro-F1
    style(ax1)
    x = np.arange(len(benches))
    width = 0.8 / len(systems)
    for i, key in enumerate(systems):
        stats = [mean_sd([r["metrics"]["strict"]["micro"]["f1"] for r in runs[(key, b)]]) if runs.get((key, b))
                 else (np.nan, 0.0) for b in benches]
        means, sds = map(np.array, zip(*stats))
        xs = x + (i - (len(systems) - 1) / 2) * width
        ax1.bar(xs, means, width, color=COLORS[key], edgecolor=SURFACE, linewidth=1.5,
                label=label(key, n_runs[key]), zorder=2)
        if n_runs[key] > 1:
            ax1.errorbar(xs, means, yerr=sds, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2, zorder=3)
        for xi, mn, sd in zip(xs, means, sds):
            if not np.isnan(mn):
                ax1.text(xi, mn + sd + 1.0, f"{mn:.1f}", ha="center", va="bottom", color=TEXT, fontsize=7)
    ax1.set_xticks(x, [BENCH_LABELS[b] for b in benches])
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Strict entity-level F1 (%)", color=TEXT_2)
    ax1.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax1.set_title("(a) Overall test-set F1 (micro)", loc="left", color=TEXT, fontsize=12, pad=12)

    # (b) DEFT2021 per-type strict F1, sorted by support
    style(ax2)
    ref = next(runs[(k, "deft2021")][0] for k in systems if runs.get((k, "deft2021")))
    support = {t: v["support"] for t, v in ref["metrics"]["strict"]["per_type"].items()}
    types = sorted(support, key=support.get)  # largest at top
    y = np.arange(len(types))
    h = 0.84 / len(systems)
    for i, key in enumerate(systems):
        rs = runs.get((key, "deft2021"), [])
        if not rs:
            continue
        stats = [mean_sd([r["metrics"]["strict"]["per_type"][t]["f1"] for r in rs]) for t in types]
        ys = y + ((len(systems) - 1) / 2 - i) * h
        ax2.barh(ys, [mn for mn, _ in stats], h, xerr=[sd for _, sd in stats] if len(rs) > 1 else None,
                 color=COLORS[key], edgecolor=SURFACE, linewidth=1,
                 error_kw={"ecolor": TEXT, "elinewidth": 0.8, "capsize": 1.5}, zorder=2)
    ax2.set_yticks(y, [f"{DEFT_TYPE_LABELS[t]}  (n={support[t]})" for t in types])
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Strict entity-level F1 (%)", color=TEXT_2)
    ax2.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["left"].set_visible(True)
    ax2.spines["left"].set_color(TEXT_2)
    ax2.set_title("(b) DEFT2021 F1 per entity type (sorted by test support)", loc="left", color=TEXT,
                  fontsize=12, pad=12)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995),
               labelcolor=TEXT, fontsize=10.5)
    fig.suptitle("French medical entity recognition: fine-tuned French BERT models vs zero-shot GLiNER models",
                 x=0.01, y=1.06, ha="left", color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.01, -0.02, "Strict = exact span and type match. Zero-shot: max span width 16 words; threshold (and, for GLiNER2 models, label descriptions) chosen on validation; "
             "fine-tuned checkpoint chosen on validation F1. Test splits from DrBenchmark.",
             color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.965))

    for ext in ("png", "pdf"):
        out = RESULTS_DIR / f"results.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
        print(out)


if __name__ == "__main__":
    main()
