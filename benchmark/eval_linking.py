"""Evaluate MER for an MER -> MEL pipeline (CONCEPT / MESURE / TEMPS / LATERALITE schema).

Systems
  * <model> linking     : fine-tuned directly on DEFT2021 converted to the linking schema
  * <model> 13-type map : earlier DEFT2021 models (13 original types), predictions converted post hoc
  * GLiNER zero-shot    : DEFT2021 prompts + "latéralité", converted with the same rules
Test sets
  * DEFT2021 test, all 4 types (in-domain for the fine-tuned models)
  * QUAERO EMEA / MEDLINE test, CONCEPT only (unseen dataset; QUAERO has no MESURE/TEMPS annotation)

    python benchmark/eval_linking.py  ->  benchmark/results/linking/LINKING_SUMMARY.md
"""

from __future__ import annotations

import argparse
import json
import statistics as st

import torch
from gliner import GLiNER

from cross_eval import predict_finetuned
from data import BENCHMARKS, ROOT, evaluate, load_split
from eval_gliner import MODEL_DIR as GLINER_DIR
from eval_gliner import PROMPTS, THRESHOLDS, at_threshold
from eval_gliner import predict as gliner_predict
from linking_schema import TYPES, convert_spans, load_linking_split

RESULTS_DIR = ROOT / "benchmark" / "results"
OUT_DIR = RESULTS_DIR / "linking"
FT_MODELS = {"camembert-bio": "CamemBERT-bio", "doctobert": "DoctoBERT", "transbert": "TransBERT-bio"}
SEEDS = [1, 2, 3]
GLINER_PROMPTS = {**PROMPTS["deft2021"], "LAT": "latéralité"}
SHORT = {"deft2021": "DEFT2021", "quaero_emea": "QUAERO EMEA", "quaero_medline": "QUAERO MEDLINE"}


def to_linking(tokens, spans, source_bench="deft2021") -> set:
    """Convert spans in an original DEFT2021-style schema (+ optional 'LAT') to the linking schema."""
    lat = {(s, e, "LATERALITE") for s, e, t in spans if t == "LAT"}
    conv = convert_spans(tokens, {x for x in spans if x[2] != "LAT"}, source_bench)
    used = {i for s, e, _ in conv for i in range(s, e)}
    return conv | {x for x in lat if not any(i in used for i in range(x[0], x[1]))}


def restrict(spans_list, types):
    return [{x for x in spans if x[2] in types} for spans in spans_list]


def score(gold, pred, bench):
    types = TYPES if bench == "deft2021" else ["CONCEPT"]
    return evaluate(restrict(gold, types), restrict(pred, types), types)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tests = {b: load_linking_split(b, "test")[0] for b in BENCHMARKS}
    gold = {b: [ex["spans"] for ex in tests[b]] for b in BENCHMARKS}
    rows = []

    # Fine-tuned: linking schema, and original 13-type schema mapped post hoc.
    for model, name in FT_MODELS.items():
        for variant, res_dir in [("linking", OUT_DIR), ("13-type → mapped", RESULTS_DIR)]:
            per_bench = {b: [] for b in BENCHMARKS}
            for seed in SEEDS:
                ckpt = json.loads((res_dir / f"{model}_deft2021_seed{seed}.json").read_text())["best_checkpoint"]
                for b in BENCHMARKS:
                    preds = predict_finetuned(ckpt, tests[b], args.device)
                    if variant != "linking":
                        preds = [to_linking(ex["tokens"], p) for ex, p in zip(tests[b], preds)]
                    per_bench[b].append(score(gold[b], preds, b))
            for b in BENCHMARKS:
                rows.append({"system": f"{name} ({variant})", "kind": variant, "test": b, "metrics": per_bench[b]})
            print(f"done {model} {variant}", flush=True)

    # GLiNER zero-shot: threshold tuned on DEFT2021 validation (linking schema), plus fixed 0.5.
    gl = GLiNER.from_pretrained(str(GLINER_DIR), load_tokenizer=True).to(args.device).eval()
    val = load_linking_split("deft2021", "validation")[0]
    raw_val, _ = gliner_predict(gl, val, GLINER_PROMPTS)

    def gl_convert(examples, raw, thr):
        return [to_linking(ex["tokens"], p) for ex, p in zip(examples, at_threshold(raw, thr))]

    sweep = {t: score([ex["spans"] for ex in val], gl_convert(val, raw_val, t), "deft2021")["strict"]["micro"]["f1"]
             for t in THRESHOLDS}
    best = max(sweep, key=sweep.get)
    for b in BENCHMARKS:
        raw, _ = gliner_predict(gl, tests[b], GLINER_PROMPTS)
        for thr, label in [(best, f"thr {best:.2f} tuned on DEFT2021 val"), (0.5, "thr 0.50 fixed")]:
            rows.append({"system": f"camembert-bio-gliner zero-shot ({label})", "kind": "gliner", "test": b,
                         "metrics": [score(gold[b], gl_convert(tests[b], raw, thr), b)]})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "linking_eval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    md = render(rows)
    (OUT_DIR / "LINKING_SUMMARY.md").write_text(md)
    print(md)


def fmt(ms, mode, key="f1", typ=None):
    vals = [100 * (m[mode]["per_type"][typ][key] if typ else m[mode]["micro"][key]) for m in ms]
    return f"{st.mean(vals):.1f}" + (f" ± {st.stdev(vals):.1f}" if len(vals) > 1 else "")


def render(rows) -> str:
    out = ["## DEFT2021 test — all 4 types (micro) and per-type strict F1", "",
           "| System | Strict P | Strict R | **Strict F1** | Lenient F1 | " + " | ".join(TYPES) + " |",
           "|---|---|---|---|---|" + "---|" * len(TYPES)]
    for r in [r for r in rows if r["test"] == "deft2021"]:
        m = r["metrics"]
        out.append(f"| {r['system']} | {fmt(m, 'strict', 'precision')} | {fmt(m, 'strict', 'recall')} | "
                   f"**{fmt(m, 'strict')}** | {fmt(m, 'lenient')} | "
                   + " | ".join(fmt(m, "strict", typ=t) for t in TYPES) + " |")
    support = rows[0]["metrics"][0]["strict"]["per_type"]
    out += ["", "Test support: " + ", ".join(f"{t} {support[t]['support']}" for t in TYPES), ""]
    for b in ["quaero_emea", "quaero_medline"]:
        out += [f"## {SHORT[b]} test — CONCEPT only (dataset never seen in training)", "",
                "| System | Strict P | Strict R | **Strict F1** | Lenient F1 |", "|---|---|---|---|---|"]
        for r in [r for r in rows if r["test"] == b]:
            m = r["metrics"]
            out.append(f"| {r['system']} | {fmt(m, 'strict', 'precision')} | {fmt(m, 'strict', 'recall')} | "
                       f"**{fmt(m, 'strict')}** | {fmt(m, 'lenient')} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    main()
