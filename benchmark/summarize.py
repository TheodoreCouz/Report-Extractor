"""Aggregate benchmark/results/*.json into markdown tables (mean ± std over seeds)."""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict

from data import BENCHMARKS, ROOT, SYSTEMS, system_of

RESULTS_DIR = ROOT / "benchmark" / "results"


def fmt(values: list[float]) -> str:
    if len(values) == 1:
        return f"{100 * values[0]:.1f}"
    return f"{100 * st.mean(values):.1f} ± {100 * st.stdev(values):.1f}"


def main() -> None:
    runs = defaultdict(list)  # (system, bench) -> [result]
    for path in sorted(RESULTS_DIR.glob("*.json")):
        r = json.loads(path.read_text())
        runs[(SYSTEMS[system_of(path)], r["benchmark"])].append(r)
    systems = [name for name in SYSTEMS.values() if any(s == name for s, _ in runs)]

    print("## Overall (test set, micro-averaged)\n")
    print("| Benchmark | System | Strict P | Strict R | Strict F1 | Lenient F1 | Macro F1 (strict) |")
    print("|---|---|---|---|---|---|---|")
    for bench in BENCHMARKS:
        for system in systems:
            rs = runs.get((system, bench))
            if not rs:
                continue
            g = lambda mode, key: [r["metrics"][mode]["micro"][key] for r in rs]  # noqa: E731
            print(
                f"| {bench} | {system} | {fmt(g('strict', 'precision'))} | {fmt(g('strict', 'recall'))} "
                f"| **{fmt(g('strict', 'f1'))}** | {fmt(g('lenient', 'f1'))} "
                f"| {fmt([r['metrics']['strict']['macro_f1'] for r in rs])} |"
            )

    for bench in BENCHMARKS:
        present = [s for s in systems if (s, bench) in runs]
        if not present:
            continue
        types = list(runs[(present[0], bench)][0]["metrics"]["strict"]["per_type"])
        print(f"\n## Per type, strict F1 — {bench}\n")
        print("| Type | Support | " + " | ".join(present) + " |")
        print("|---|---|" + "---|" * len(present))
        for t in sorted(types, key=lambda t: -runs[(present[0], bench)][0]["metrics"]["strict"]["per_type"][t]["support"]):
            support = runs[(present[0], bench)][0]["metrics"]["strict"]["per_type"][t]["support"]
            cells = [fmt([r["metrics"]["strict"]["per_type"][t]["f1"] for r in runs[(s, bench)]]) for s in present]
            print(f"| {t} | {support} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
