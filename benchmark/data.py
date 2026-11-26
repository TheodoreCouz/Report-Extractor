"""Shared data loading and entity-level metrics for the French MER benchmarks."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# name -> (dataset dir, config dir)
BENCHMARKS = {
    "deft2021": ("DEFT2021", "ner"),
    "quaero_emea": ("QUAERO", "emea"),
    "quaero_medline": ("QUAERO", "medline"),
}


# System key (= results file prefix, e.g. "doctobert_deft2021_seed1.json") -> display name, in plot order.
SYSTEMS = {
    "camembert-bio": "CamemBERT-bio fine-tuned",
    "doctobert": "DoctoBERT fine-tuned",
    "transbert": "TransBERT-bio fine-tuned",
    "doctomodernbert": "DoctoModernBERT fine-tuned",
    "gliner": "camembert-bio-gliner (zero-shot)",
    "finemed": "finemed-entity-extractor-fr (zero-shot)",
    "rntc-gliner2": "gliner2-fr-biomed-v3c (zero-shot)",
}


def system_of(path: Path) -> str:
    return path.name.split("_")[0]


def load_split(benchmark: str, split: str) -> tuple[list[dict], list[str]]:
    """Return (examples, tag_names). Each example: {tokens, tags, spans}.

    `spans` is a set of (start_token, end_token_exclusive, type).
    """
    ds, cfg = BENCHMARKS[benchmark]
    table = pq.read_table(DATA_DIR / ds / cfg / f"{split}-00000-of-00001.parquet")
    meta = json.loads(table.schema.metadata[b"huggingface"])
    tag_names = meta["info"]["features"]["ner_tags"]["feature"]["names"]
    examples = []
    for row in table.to_pylist():
        tags = [tag_names[t] for t in row["ner_tags"]]
        examples.append({"tokens": row["tokens"], "tags": tags, "spans": bio_to_spans(tags)})
    return examples, tag_names


def entity_types(tag_names: list[str]) -> list[str]:
    return sorted({t[2:] for t in tag_names if t != "O"})


def bio_to_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Convert BIO tags to spans. A stray I- tag (no matching B-) opens a new entity."""
    spans, start, cur = set(), None, None
    for i, tag in enumerate(tags + ["O"]):
        prefix, typ = (tag[:1], tag[2:]) if tag != "O" else ("O", None)
        if cur is not None and (prefix != "I" or typ != cur):
            spans.add((start, i, cur))
            start, cur = None, None
        if prefix == "B" or (prefix == "I" and cur is None):
            start, cur = i, typ
    return spans


def tokens_to_text(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Join tokens with spaces and return the text plus per-token char offsets."""
    offsets, pos = [], 0
    for tok in tokens:
        offsets.append((pos, pos + len(tok)))
        pos += len(tok) + 1
    return " ".join(tokens), offsets


def char_span_to_tokens(start: int, end: int, offsets: list[tuple[int, int]]) -> tuple[int, int] | None:
    idx = [i for i, (s, e) in enumerate(offsets) if s < end and e > start]
    return (idx[0], idx[-1] + 1) if idx else None


def evaluate(gold: list[set], pred: list[set], types: list[str]) -> dict:
    """Entity-level metrics.

    strict: same start, end and type (seqeval-style).
    lenient: same type and overlapping tokens (each gold / pred counted once).
    """
    counts = {mode: defaultdict(lambda: [0, 0, 0]) for mode in ("strict", "lenient")}  # tp_p, n_pred, n_gold / tp_g
    lenient_tp_gold = defaultdict(int)
    for g, p in zip(gold, pred):
        for s, e, t in p:
            counts["strict"][t][1] += 1
            counts["lenient"][t][1] += 1
            if (s, e, t) in g:
                counts["strict"][t][0] += 1
            if any(gt == t and gs < e and s < ge for gs, ge, gt in g):
                counts["lenient"][t][0] += 1
        for s, e, t in g:
            counts["strict"][t][2] += 1
            counts["lenient"][t][2] += 1
            if any(pt == t and ps < e and s < pe for ps, pe, pt in p):
                lenient_tp_gold[t] += 1

    def prf(tp_p, n_pred, tp_g, n_gold):
        p = tp_p / n_pred if n_pred else 0.0
        r = tp_g / n_gold if n_gold else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": p, "recall": r, "f1": f, "support": n_gold}

    out = {}
    for mode in ("strict", "lenient"):
        c = counts[mode]
        per_type = {}
        for t in types:
            tp_p, n_pred, n_gold = c[t]
            tp_g = tp_p if mode == "strict" else lenient_tp_gold[t]
            per_type[t] = prf(tp_p, n_pred, tp_g, n_gold)
        tot_tp_p = sum(c[t][0] for t in types)
        tot_pred = sum(c[t][1] for t in types)
        tot_gold = sum(c[t][2] for t in types)
        tot_tp_g = tot_tp_p if mode == "strict" else sum(lenient_tp_gold[t] for t in types)
        micro = prf(tot_tp_p, tot_pred, tot_tp_g, tot_gold)
        macro_f1 = sum(per_type[t]["f1"] for t in types) / len(types)
        out[mode] = {"micro": micro, "macro_f1": macro_f1, "per_type": per_type}
    return out
