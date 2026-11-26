"""Zero-shot evaluation of French GLiNER2 models on DEFT2021 and QUAERO.

Same protocol as eval_gliner.py (camembert-bio-gliner): the same French label prompts,
flat (non-overlapping) decoding, and hyperparameters chosen on the validation split by
strict micro-F1, then applied once to the test split. No training data is used.

The maximum span width is fixed by --max-width (default 16, same as eval_gliner.py; GLiNER2
only scores spans <= max_width and its default 8 cuts off ~8% of DEFT2021 gold spans).
Tuned on validation: the confidence threshold and the prompt style: "plain" (label names only, as for camembert-bio-gliner) or "described"
(label name + short French description, GLiNER2's native format; without it
gliner2-fr-biomed-v3c predicts almost nothing). Descriptions are generic definitions of each
type from the annotation schemes, not drawn from the test data.

    python benchmark/eval_gliner2.py --model finemed [--device cuda] [--max-width 16]
    python benchmark/eval_gliner2.py --model rntc-gliner2
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from gliner2 import GLiNER2

from data import BENCHMARKS, ROOT, char_span_to_tokens, entity_types, evaluate, load_split, tokens_to_text
from eval_gliner import MAX_WIDTH, PROMPTS
from eval_gliner import THRESHOLDS as GLINER_THRESHOLDS

RESULTS_DIR = ROOT / "benchmark" / "results"
# GLiNER2 scores run lower than GLiNER's: finemed hit the 0.05 floor of the shared grid, so extend it down.
THRESHOLDS = [0.01, 0.02, 0.03] + GLINER_THRESHOLDS
PROMPT_STYLES = ["plain", "described"]

# Short French description per gold type (GLiNER2 accepts {label: description}).
DESCRIPTIONS = {
    "deft2021": {
        "anatomie": "partie du corps : organe, tissu, os, région anatomique",
        "date": "date calendaire ou année",
        "dose": "dose ou quantité de médicament administrée",
        "duree": "durée d'un événement, d'un symptôme ou d'un traitement",
        "examen": "examen clinique, biologique ou d'imagerie, test diagnostique",
        "frequence": "fréquence d'administration ou de survenue",
        "mode": "voie ou mode d'administration d'un traitement",
        "moment": "moment ou repère temporel relatif à un événement",
        "pathologie": "maladie, syndrome ou diagnostic",
        "sosy": "signe clinique, symptôme ou résultat anormal",
        "substance": "médicament ou substance chimique ou biologique",
        "traitement": "traitement ou intervention thérapeutique : chirurgie, chimiothérapie, radiothérapie",
        "valeur": "valeur ou résultat chiffré d'un examen ou d'une mesure",
    },
    "quaero": {
        "ANAT": "structure anatomique : organe, tissu, cellule, partie du corps",
        "CHEM": "médicament, substance chimique ou biologique, principe actif",
        "DEVI": "dispositif médical : instrument, implant, matériel médical",
        "DISO": "maladie, trouble, syndrome, symptôme ou signe clinique",
        "GEOG": "lieu géographique : pays, ville, région",
        "LIVB": "être vivant : humain, groupe de personnes, animal, micro-organisme",
        "OBJC": "objet manufacturé non médical",
        "PHEN": "phénomène biologique ou environnemental",
        "PHYS": "fonction ou paramètre physiologique",
        "PROC": "procédure médicale : acte diagnostique ou thérapeutique, chirurgie, examen",
    },
}

# System key (= results file prefix, see data.SYSTEMS) -> (local dir, display name)
MODELS = {
    "finemed": (ROOT / "models" / "finemed-entity-extractor-fr", "doctolib-lab/finemed-entity-extractor-fr"),
    "rntc-gliner2": (ROOT / "models" / "gliner2-fr-biomed-v3c", "rntc/gliner2-fr-biomed-v3c"),
}


def set_max_width(model, width: int) -> None:
    # The span marker is nested inside the span-rep layer; every copy of max_width must agree.
    for _, module in model.named_modules():
        if hasattr(module, "max_width"):
            module.max_width = width


def predict(model, examples, prompts: dict[str, str], descriptions: dict[str, str] | None = None,
            batch_size: int = 16) -> tuple[list[list], float]:
    """Return per-example lists of (start_tok, end_tok, type, score) at the lowest threshold.

    Overlaps are kept here (GLiNER2 decodes each label independently); flat decoding
    across labels happens in `at_threshold`.
    """
    label_to_type = {v: k for k, v in prompts.items()}
    labels = {p: descriptions[t] for t, p in prompts.items()} if descriptions else list(prompts.values())
    texts, offsets = zip(*(tokens_to_text(ex["tokens"]) for ex in examples))
    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.batch_extract_entities(
            list(texts), labels, batch_size=batch_size, threshold=min(THRESHOLDS),
            include_confidence=True, include_spans=True, overlap_policy="allow",
        )
    elapsed = time.perf_counter() - t0
    preds = []
    for out, offs in zip(outputs, offsets):
        spans = []
        for label, ents in out["entities"].items():
            for ent in ents:
                tok = char_span_to_tokens(ent["start"], ent["end"], offs)
                if tok:
                    spans.append((tok[0], tok[1], label_to_type[label], float(ent["confidence"])))
        preds.append(spans)
    return preds, elapsed


def at_threshold(preds, thr) -> list[set]:
    """Greedy flat decoding (as GLiNER's flat_ner): keep spans >= thr by descending score, skip overlaps."""
    out = []
    for p in preds:
        taken: list[tuple[int, int]] = []
        kept = set()
        for s, e, t, sc in sorted(p, key=lambda x: (-x[3], x[0], x[1])):
            if sc < thr:
                break
            if all(e <= ts or s >= te for ts, te in taken):
                taken.append((s, e))
                kept.add((s, e, t))
        out.append(kept)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    parser.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    args = parser.parse_args()

    model_dir, display = MODELS[args.model]
    model = GLiNER2.from_pretrained(str(model_dir)).to(args.device).eval()
    set_max_width(model, args.max_width)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for bench in args.benchmarks:
        schema = "quaero" if bench.startswith("quaero") else "deft2021"
        prompts = PROMPTS[schema]
        descs = {"plain": None, "described": DESCRIPTIONS[schema]}
        val, tag_names = load_split(bench, "validation")
        test, _ = load_split(bench, "test")
        types = entity_types(tag_names)
        assert set(types) == set(prompts), (bench, types)
        val_gold = [ex["spans"] for ex in val]

        sweep = {}  # "style|thr" -> val strict micro-F1
        for style in PROMPT_STYLES:
            val_preds, _ = predict(model, val, prompts, descs[style])
            for thr in THRESHOLDS:
                sweep[f"{style}|{thr}"] = evaluate(val_gold, at_threshold(val_preds, thr), types)["strict"]["micro"]["f1"]
        best = max(sweep, key=sweep.get)
        best_style, best_thr = best.split("|")[0], float(best.split("|")[1])
        best_by_style = {st: max((v, k) for k, v in sweep.items() if k.startswith(st + "|")) for st in PROMPT_STYLES}

        test_preds, elapsed = predict(model, test, prompts, descs[best_style])
        metrics = evaluate([ex["spans"] for ex in test], at_threshold(test_preds, best_thr), types)
        result = {
            "model": f"{display} (zero-shot)",
            "benchmark": bench,
            "threshold": best_thr,
            "max_width": args.max_width,
            "max_pred_span_words": max((e - s for p in test_preds for s, e, _, _ in p), default=0),
            "prompt_style": best_style,
            "val_best_by_style": {st: {"setting": k, "val_f1": v} for st, (v, k) in best_by_style.items()},
            "val_sweep": sweep,
            "prompts": prompts,
            "descriptions": descs[best_style],
            "test_sentences": len(test),
            "test_seconds": elapsed,
            "device": args.device,
            "metrics": metrics,
        }
        (RESULTS_DIR / f"{args.model}_{bench}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        m = metrics["strict"]["micro"]
        print(
            f"{args.model:13s} {bench:15s} {best_style:9s} w={args.max_width:2d} thr={best_thr:.2f}  strict P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f}  lenient F1={metrics['lenient']['micro']['f1']:.3f}  ({elapsed:.1f}s)",
            flush=True,
        )
        print("    val best per style: " + "  ".join(f"{st}={v:.3f} ({k})" for st, (v, k) in best_by_style.items()), flush=True)


if __name__ == "__main__":
    main()
