"""Cross-dataset generalisation: fine-tuned models evaluated on a benchmark they were NOT trained on,
compared with zero-shot camembert-bio-gliner on the same test sets.

Settings
  A. same schema, new domain : QUAERO EMEA <-> QUAERO MEDLINE, all 10 QUAERO types.
  B. new dataset, shared types: DEFT2021 <-> QUAERO, on 4 coarse types that both schemas cover:
       DISO <- pathologie + sosy | ANAT <- anatomie | CHEM <- substance | PROC <- examen + traitement
     Types outside these 4 are dropped from gold and predictions.

No target-domain data is used by the fine-tuned models. GLiNER is reported at a fixed threshold (0.5,
fully zero-shot) and at its threshold tuned on the target validation split (optimistic for GLiNER).

    python benchmark/cross_eval.py [--device cuda]
    -> benchmark/results/cross/CROSS_SUMMARY.md + per-cell JSON
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict

import torch
from gliner import GLiNER
from transformers import AutoModelForTokenClassification, AutoTokenizer

from data import BENCHMARKS, ROOT, bio_to_spans, entity_types, evaluate, load_split
from eval_gliner import MODEL_DIR as GLINER_DIR
from eval_gliner import PROMPTS, at_threshold
from eval_gliner import predict as gliner_predict

RESULTS_DIR = ROOT / "benchmark" / "results"
OUT_DIR = RESULTS_DIR / "cross"
FT_MODELS = {"camembert-bio": "CamemBERT-bio", "doctobert": "DoctoBERT", "transbert": "TransBERT-bio"}
SEEDS = [1, 2, 3]
GLINER_FIXED_THRESHOLD = 0.5

COARSE = {
    "deft2021": {"pathologie": "DISO", "sosy": "DISO", "anatomie": "ANAT", "substance": "CHEM",
                 "examen": "PROC", "traitement": "PROC"},
    "quaero": {"DISO": "DISO", "ANAT": "ANAT", "CHEM": "CHEM", "PROC": "PROC"},
}
COARSE_TYPES = ["ANAT", "CHEM", "DISO", "PROC"]


def schema(bench: str) -> str:
    return "quaero" if bench.startswith("quaero") else "deft2021"


def to_coarse(spans: set, bench: str) -> set:
    m = COARSE[schema(bench)]
    return {(s, e, m[t]) for s, e, t in spans if t in m}


@torch.no_grad()
def predict_finetuned(ckpt: str, examples: list[dict], device: str, batch_size: int = 32) -> list[set]:
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForTokenClassification.from_pretrained(ckpt).to(device).eval()
    id2label = model.config.id2label
    preds = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        enc = tok([ex["tokens"] for ex in batch], is_split_into_words=True, truncation=True, max_length=512,
                  padding=True, return_tensors="pt")
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).cpu()
        for j, ex in enumerate(batch):
            tags, prev = ["O"] * len(ex["tokens"]), None
            for pos, w in enumerate(enc.word_ids(j)):
                if w is not None and w != prev:
                    tags[w] = id2label[int(logits[j, pos])]
                prev = w
            preds.append(bio_to_spans(tags))
    del model
    torch.cuda.empty_cache()
    return preds


def cells() -> list[tuple[str, str, str]]:
    """(setting, source_or_None, target). source=None means GLiNER (no training data)."""
    out = []
    for src, tgt in [("quaero_emea", "quaero_medline"), ("quaero_medline", "quaero_emea")]:
        out.append(("A", src, tgt))
    for tgt in BENCHMARKS:
        for src in BENCHMARKS:
            out.append(("B", src, tgt))  # includes in-domain (src == tgt) as reference
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tests = {b: load_split(b, "test") for b in BENCHMARKS}
    gold = {b: [ex["spans"] for ex in tests[b][0]] for b in BENCHMARKS}
    full_types = {b: entity_types(tests[b][1]) for b in BENCHMARKS}

    # 1) Fine-tuned predictions: every (model, source, seed) checkpoint on every test set.
    ft_preds = {}  # (model, src, seed, tgt) -> list[set] in the source schema
    for model in FT_MODELS:
        for src in BENCHMARKS:
            for seed in SEEDS:
                res = json.loads((RESULTS_DIR / f"{model}_{src}_seed{seed}.json").read_text())
                for tgt in BENCHMARKS:
                    ft_preds[(model, src, seed, tgt)] = predict_finetuned(
                        res["best_checkpoint"], tests[tgt][0], args.device
                    )
                print(f"predicted {model} {src} seed{seed}", flush=True)

    # 2) GLiNER predictions on every test set (target-schema prompts), two thresholds.
    gl = GLiNER.from_pretrained(str(GLINER_DIR), load_tokenizer=True).to(args.device).eval()
    gl_preds = {}
    for tgt in BENCHMARKS:
        raw, _ = gliner_predict(gl, tests[tgt][0], PROMPTS[schema(tgt)])
        tuned = json.loads((RESULTS_DIR / f"gliner_{tgt}.json").read_text())["threshold"]
        gl_preds[(tgt, "fixed")] = at_threshold(raw, GLINER_FIXED_THRESHOLD)
        gl_preds[(tgt, "tuned")] = at_threshold(raw, tuned)
        gl_preds[(tgt, "tuned_value")] = tuned

    # 3) Score.
    rows = []
    for setting, src, tgt in cells():
        if setting == "A":
            g, types, conv = gold[tgt], full_types[tgt], (lambda p, b: p)
        else:
            g, types, conv = [to_coarse(x, tgt) for x in gold[tgt]], COARSE_TYPES, to_coarse
        for model, name in FT_MODELS.items():
            ms = [evaluate(g, [conv(p, src) for p in ft_preds[(model, src, seed, tgt)]], types) for seed in SEEDS]
            rows.append({"setting": setting, "system": f"{name} fine-tuned", "train": src, "test": tgt,
                         "in_domain": src == tgt, "metrics_per_seed": ms})
    for setting, tgts in [("A", ["quaero_medline", "quaero_emea"]), ("B", list(BENCHMARKS))]:
        for tgt in tgts:
            for mode in ("fixed", "tuned"):
                p = gl_preds[(tgt, mode)]
                if setting == "B":
                    g, types, p = [to_coarse(x, tgt) for x in gold[tgt]], COARSE_TYPES, [to_coarse(x, tgt) for x in p]
                else:
                    g, types = gold[tgt], full_types[tgt]
                thr = GLINER_FIXED_THRESHOLD if mode == "fixed" else gl_preds[(tgt, "tuned_value")]
                rows.append({"setting": setting, "system": f"camembert-bio-gliner zero-shot (thr {thr:.2f}"
                             + (", tuned on target val)" if mode == "tuned" else ", fixed)"),
                             "train": None, "test": tgt, "in_domain": False,
                             "metrics_per_seed": [evaluate(g, p, types)]})

    (OUT_DIR / "cross_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    md = render(rows)
    (OUT_DIR / "CROSS_SUMMARY.md").write_text(md)
    print(md)


def agg(ms: list[dict], mode: str, key: str = "f1") -> str:
    vals = [100 * m[mode]["micro"][key] for m in ms]
    return f"{st.mean(vals):.1f}" + (f" ± {st.stdev(vals):.1f}" if len(vals) > 1 else "")


SHORT = {"deft2021": "DEFT2021", "quaero_emea": "EMEA", "quaero_medline": "MEDLINE", None: "—"}


def render(rows: list[dict]) -> str:
    lines = []
    titles = {
        "A": "## A. Same schema, new domain (QUAERO, all 10 types)",
        "B": "## B. New dataset, 4 shared types (DISO, ANAT, CHEM, PROC)",
    }
    for setting in ("A", "B"):
        lines += [titles[setting], ""]
        tests = sorted({r["test"] for r in rows if r["setting"] == setting}, key=list(BENCHMARKS).index)
        for tgt in tests:
            lines += [f"### Test set: {SHORT[tgt]}", "",
                      "| System | Trained on | Strict P | Strict R | Strict F1 | Lenient F1 |", "|---|---|---|---|---|---|"]
            sel = [r for r in rows if r["setting"] == setting and r["test"] == tgt]
            sel.sort(key=lambda r: (r["in_domain"], r["train"] is None, r["system"]))
            for r in sel:
                ms = r["metrics_per_seed"]
                tag = " *(in-domain reference)*" if r["in_domain"] else ""
                lines.append(f"| {r['system']}{tag} | {SHORT[r['train']]} | {agg(ms, 'strict', 'precision')} | "
                             f"{agg(ms, 'strict', 'recall')} | **{agg(ms, 'strict')}** | {agg(ms, 'lenient')} |")
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
