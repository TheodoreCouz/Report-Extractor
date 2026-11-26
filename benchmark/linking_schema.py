"""Entity schema for an MER -> MEL pipeline: CONCEPT / MESURE / TEMPS / LATERALITE.

CONCEPT spans are meant to be linked to a terminology (UMLS / SNOMED CT) by a downstream MEL step,
which supplies their semantic type. MESURE, TEMPS and LATERALITE are not linkable and are kept as
typed attributes.

Conversion from the original annotations:
  DEFT2021  CONCEPT <- pathologie, sosy, anatomie, substance, examen, traitement, mode
            MESURE  <- valeur, dose
            TEMPS   <- date, duree, moment, frequence
  QUAERO    CONCEPT <- all 10 UMLS semantic groups (QUAERO has no MESURE / TEMPS annotation)

Neither corpus annotates laterality, and DEFT2021 concept spans often embed laterality words and
measurements. Silver rules (below) therefore:
  * split laterality words out of CONCEPT spans into LATERALITE (except inside named structures such
    as "ventricule gauche" or "muscle droit interne"), and tag stray laterality words as LATERALITE;
  * split number+unit groups ("18 mm", "7/10") out of CONCEPT spans into MESURE;
  * trim function words / punctuation left at the edges of the remaining CONCEPT pieces.
"""

from __future__ import annotations

import re

from data import bio_to_spans, load_split

TYPES = ["CONCEPT", "LATERALITE", "MESURE", "TEMPS"]
TAG_NAMES = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]

TYPE_MAP = {
    "deft2021": {
        "pathologie": "CONCEPT", "sosy": "CONCEPT", "anatomie": "CONCEPT", "substance": "CONCEPT",
        "examen": "CONCEPT", "traitement": "CONCEPT", "mode": "CONCEPT",
        "valeur": "MESURE", "dose": "MESURE",
        "date": "TEMPS", "duree": "TEMPS", "moment": "TEMPS", "frequence": "TEMPS",
    },
    "quaero": {t: "CONCEPT" for t in ["ANAT", "CHEM", "DEVI", "DISO", "GEOG", "LIVB", "OBJC", "PHEN", "PHYS", "PROC"]},
}

_LAT = re.compile(
    r"^(droite?s?|gauches?|(bi|uni|contro|homo|ipsi)lat[ée]ra(l|le|les|ux)|bilat\.?)$", re.IGNORECASE
)
_LAT_CASED = {"OD", "OG", "ODG", "ODT"}
# "droit/gauche" that names a structure rather than a side.
_STRUCTURE_BEFORE = {
    "ventricule", "ventricules", "ventriculaire", "oreillette", "oreillettes", "auriculaire", "cœur", "coeur",
    "côlon", "colon", "colique", "angle", "muscle", "muscles", "hémicolectomie",
}
_RECTUS_AFTER = {"interne", "externe", "supérieur", "inférieur", "latéral", "médial", "fémoral", "antérieur"}

_NUM = re.compile(r"^[+\-−±]?\d+([.,]\d+)?$")
_NUM_WITH_UNIT = re.compile(r"^[+\-−±]?\d+([.,]\d+)?(mm|cm|m|ml|mL|l|L|dl|mg|g|kg|µg|μg|µm|μm|µV|μV|%|°C?|h|j|ms|Hz)$")
_UNITS = {
    "mm", "cm", "m", "km", "ml", "mL", "l", "L", "dl", "dL", "cl", "mg", "g", "kg", "µg", "μg", "mcg", "ng", "%", "°",
    "°C", "mmHg", "cmH2O", "µm", "μm", "nm", "µV", "μV", "mV", "Hz", "ms", "s", "mmol", "µmol", "μmol", "UI", "U",
    "dioptries", "dioptrie", "δ", "D", "m2", "m²", "mm3", "mm²", "cm3", "cm²", "bpm", "mEq", "g/L", "mg/L", "mg/dl",
    "Giga/L", "G/L", "T/L", "/mm3", "PPM", "ppm", "mU", "mUI", "µUI", "μUI", "pg", "nmol", "pmol", "UI/l", "UI/L",
    "U/L", "U/l", "mmol/l", "mmol/L", "g/l", "g/dl", "mg/l",
}
_JOIN = {"/", "x", "×", "-", "à"}
_TRIM = {
    "et", "ou", "la", "le", "les", "l'", "l’", "de", "du", "des", "d'", "d’", "à", "au", "aux", "en", "avec", "sans",
    "par", "pour", "sur", "est", "était", "sont", "étaient", "mesurant", "un", "une", ",", ";", ":", "(", ")", ".",
    "-", "–", "«", "»", '"',
}


def schema_of(bench: str) -> str:
    return "quaero" if bench.startswith("quaero") else "deft2021"


def is_laterality(tokens: list[str], i: int) -> bool:
    w = tokens[i]
    if w in _LAT_CASED:
        return True
    if not _LAT.match(w):
        return False
    prev = tokens[i - 1].lower() if i > 0 else ""
    nxt = tokens[i + 1].lower() if i + 1 < len(tokens) else ""
    if prev in _STRUCTURE_BEFORE:
        return False
    if w.lower().startswith("droit") and nxt in _RECTUS_AFTER:  # rectus muscles, e.g. "droit interne"
        return False
    return True


def measure_runs(tokens: list[str], start: int, end: int) -> list[tuple[int, int]]:
    """Number+unit groups inside tokens[start:end]: '18 mm', '7 / 10', '8 / 4 cm', '75 %', '10mm'."""
    runs, i = [], start
    while i < end:
        if _NUM_WITH_UNIT.match(tokens[i]):
            runs.append((i, i + 1))
            i += 1
            continue
        if not _NUM.match(tokens[i]):
            i += 1
            continue
        j, has_ratio = i + 1, False
        while j + 1 < end and tokens[j] in _JOIN and _NUM.match(tokens[j + 1]):
            has_ratio = has_ratio or tokens[j] == "/"
            j += 2
        has_unit = False
        if j < end and tokens[j] in _UNITS:
            has_unit, j = True, j + 1
            while j + 1 < end and tokens[j] == "/" and tokens[j + 1] in _UNITS | {"m2", "h", "j", "min", "jour", "24h"}:
                j += 2
        if has_unit or has_ratio:
            runs.append((i, j))
        i = max(j, i + 1)
    return runs


def _trim(tokens: list[str], s: int, e: int) -> tuple[int, int]:
    while s < e and tokens[s].lower() in _TRIM:
        s += 1
    while e > s and tokens[e - 1].lower() in _TRIM:
        e -= 1
    return s, e


def convert_spans(tokens: list[str], spans: set, bench: str) -> set:
    tmap = TYPE_MAP[schema_of(bench)]
    out: set = set()
    covered = [False] * len(tokens)
    for s, e, t in spans:
        if t not in tmap:
            continue
        for i in range(s, e):
            covered[i] = True
        new = tmap[t]
        if new != "CONCEPT":
            out.add((s, e, new))
            continue
        # Split CONCEPT span into CONCEPT / LATERALITE / MESURE pieces.
        labels = ["CONCEPT"] * (e - s)
        for ms, me in measure_runs(tokens, s, e):
            for i in range(ms, me):
                labels[i - s] = "MESURE"
        for i in range(s, e):
            if labels[i - s] == "CONCEPT" and is_laterality(tokens, i):
                labels[i - s] = "LATERALITE"
        i = s
        while i < e:
            j = i
            while j < e and labels[j - s] == labels[i - s]:
                j += 1
            ps, pe = (i, j) if labels[i - s] != "CONCEPT" else _trim(tokens, i, j)
            if pe > ps:
                out.add((ps, pe, labels[i - s]))
            i = j
    for i, w in enumerate(tokens):
        if not covered[i] and is_laterality(tokens, i):
            out.add((i, i + 1, "LATERALITE"))
    return out


def spans_to_tags(n: int, spans: set) -> list[str]:
    tags = ["O"] * n
    for s, e, t in sorted(spans):
        tags[s] = f"B-{t}"
        for i in range(s + 1, e):
            tags[i] = f"I-{t}"
    return tags


def load_linking_split(bench: str, split: str) -> tuple[list[dict], list[str]]:
    """Like data.load_split, but in the CONCEPT/MESURE/TEMPS/LATERALITE schema."""
    examples, _ = load_split(bench, split)
    out = []
    for ex in examples:
        spans = convert_spans(ex["tokens"], ex["spans"], bench)
        tags = spans_to_tags(len(ex["tokens"]), spans)
        out.append({"tokens": ex["tokens"], "tags": tags, "spans": bio_to_spans(tags)})
    return out, TAG_NAMES


def convert_predictions(tokens: list[str], spans: set, bench: str) -> set:
    """Map predictions made in an original schema (e.g. GLiNER prompts) to the linking schema."""
    return convert_spans(tokens, spans, bench)
