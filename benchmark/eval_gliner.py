"""Zero-shot evaluation of camembert-bio-gliner on DEFT2021 and QUAERO.

The confidence threshold is chosen on the validation split (best strict micro-F1),
then applied once to the test split. No training data is used. The maximum span width
(words) is fixed by --max-width (default 16, shared with eval_gliner2.py; the checkpoint
was trained with 12, and its span layer has no width-dependent parameters).

    python benchmark/eval_gliner.py [--device cuda] [--max-width 16]
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from gliner import GLiNER

from data import BENCHMARKS, ROOT, char_span_to_tokens, entity_types, evaluate, load_split, tokens_to_text

MODEL_DIR = ROOT / "models" / "camembert-bio-gliner-v0.1"
RESULTS_DIR = ROOT / "benchmark" / "results"
MAX_WIDTH = 16
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

# French natural-language prompts for each gold entity type.
PROMPTS = {
    "deft2021": {
        "anatomie": "anatomie",
        "date": "date",
        "dose": "dose",
        "duree": "durée",
        "examen": "examen médical",
        "frequence": "fréquence",
        "mode": "mode d'administration",
        "moment": "moment",
        "pathologie": "pathologie",
        "sosy": "signe ou symptôme",
        "substance": "substance",
        "traitement": "traitement",
        "valeur": "valeur",
    },
    "quaero": {
        "ANAT": "anatomie",
        "CHEM": "produit chimique ou médicament",
        "DEVI": "dispositif médical",
        "DISO": "maladie ou trouble",
        "GEOG": "zone géographique",
        "LIVB": "être vivant",
        "OBJC": "objet",
        "PHEN": "phénomène",
        "PHYS": "physiologie",
        "PROC": "procédure médicale",
    },
}


def predict(model, examples, prompts: dict[str, str], batch_size: int = 8) -> tuple[list[list], float]:
    """Return per-example lists of (start_tok, end_tok, type, score) at the lowest threshold."""
    label_to_type = {v: k for k, v in prompts.items()}
    labels = list(prompts.values())
    texts, offsets = zip(*(tokens_to_text(ex["tokens"]) for ex in examples))
    t0 = time.perf_counter()
    outputs = model.inference(list(texts), labels, flat_ner=True, threshold=min(THRESHOLDS), batch_size=batch_size)
    elapsed = time.perf_counter() - t0
    preds = []
    for ents, offs in zip(outputs, offsets):
        spans = []
        for ent in ents:
            tok = char_span_to_tokens(ent["start"], ent["end"], offs)
            if tok:
                spans.append((tok[0], tok[1], label_to_type[ent["label"]], float(ent["score"])))
        preds.append(spans)
    return preds, elapsed


def set_max_width(model, width: int) -> None:
    # The data processor shares model.config; span-rep modules keep their own copy.
    model.config.max_width = width
    for _, module in model.named_modules():
        if hasattr(module, "max_width"):
            module.max_width = width


def at_threshold(preds, thr) -> list[set]:
    # Greedy flat decoding processes spans by descending score, so filtering the
    # lowest-threshold output gives the same result as decoding at `thr`.
    return [{(s, e, t) for s, e, t, sc in p if sc >= thr} for p in preds]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    args = parser.parse_args()

    model = GLiNER.from_pretrained(str(MODEL_DIR), load_tokenizer=True).to(args.device).eval()
    set_max_width(model, args.max_width)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for bench in BENCHMARKS:
        prompts = PROMPTS["quaero" if bench.startswith("quaero") else "deft2021"]
        val, tag_names = load_split(bench, "validation")
        test, _ = load_split(bench, "test")
        types = entity_types(tag_names)
        assert set(types) == set(prompts), (bench, types)

        val_preds, _ = predict(model, val, prompts)
        val_gold = [ex["spans"] for ex in val]
        sweep = {thr: evaluate(val_gold, at_threshold(val_preds, thr), types)["strict"]["micro"]["f1"] for thr in THRESHOLDS}
        best_thr = max(sweep, key=sweep.get)

        test_preds, elapsed = predict(model, test, prompts)
        metrics = evaluate([ex["spans"] for ex in test], at_threshold(test_preds, best_thr), types)
        result = {
            "model": "camembert-bio-gliner-v0.1 (zero-shot)",
            "benchmark": bench,
            "threshold": best_thr,
            "max_width": args.max_width,
            "max_pred_span_words": max((e - s for p in test_preds for s, e, _, _ in p), default=0),
            "val_threshold_sweep": sweep,
            "prompts": prompts,
            "test_sentences": len(test),
            "test_seconds": elapsed,
            "device": args.device,
            "metrics": metrics,
        }
        (RESULTS_DIR / f"gliner_{bench}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        m = metrics["strict"]["micro"]
        print(
            f"{bench:15s} w={args.max_width} thr={best_thr:.2f}  strict P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"
            f"  lenient F1={metrics['lenient']['micro']['f1']:.3f}  ({elapsed:.1f}s)"
        )


if __name__ == "__main__":
    main()
