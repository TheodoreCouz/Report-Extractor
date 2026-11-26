## DEFT2021 test — all 4 types (micro) and per-type strict F1

| System | Strict P | Strict R | **Strict F1** | Lenient F1 | CONCEPT | LATERALITE | MESURE | TEMPS |
|---|---|---|---|---|---|---|---|---|
| CamemBERT-bio (linking) | 72.2 ± 0.2 | 73.1 ± 0.1 | **72.6 ± 0.2** | 92.4 ± 0.1 | 71.5 ± 0.2 | 99.4 ± 0.0 | 75.1 ± 1.1 | 65.8 ± 0.2 |
| CamemBERT-bio (13-type → mapped) | 73.8 ± 0.2 | 75.1 ± 0.5 | **74.5 ± 0.2** | 92.9 ± 0.1 | 73.3 ± 0.1 | 100.0 ± 0.0 | 78.7 ± 1.1 | 67.2 ± 0.6 |
| DoctoBERT (linking) | 74.2 ± 0.6 | 74.4 ± 0.3 | **74.3 ± 0.4** | 93.3 ± 0.0 | 72.8 ± 0.4 | 99.5 ± 0.0 | 76.8 ± 0.4 | 70.5 ± 0.4 |
| DoctoBERT (13-type → mapped) | 75.0 ± 0.1 | 76.7 ± 0.1 | **75.8 ± 0.1** | 93.7 ± 0.1 | 74.9 ± 0.1 | 100.0 ± 0.0 | 78.4 ± 1.4 | 69.0 ± 0.1 |
| TransBERT-bio (linking) | 72.0 ± 0.6 | 73.6 ± 0.3 | **72.8 ± 0.4** | 92.7 ± 0.1 | 71.5 ± 0.3 | 99.5 ± 0.0 | 75.4 ± 0.9 | 67.1 ± 1.3 |
| TransBERT-bio (13-type → mapped) | 73.6 ± 0.3 | 75.0 ± 0.4 | **74.3 ± 0.0** | 93.3 ± 0.1 | 73.0 ± 0.1 | 99.9 ± 0.1 | 79.0 ± 0.7 | 67.3 ± 1.1 |
| camembert-bio-gliner zero-shot (thr 0.25 tuned on DEFT2021 val) | 49.3 | 50.4 | **49.8** | 84.7 | 50.4 | 86.4 | 50.5 | 21.8 |
| camembert-bio-gliner zero-shot (thr 0.50 fixed) | 53.7 | 42.4 | **47.4** | 78.3 | 48.0 | 92.7 | 34.3 | 22.9 |

Test support: CONCEPT 4801, LATERALITE 323, MESURE 574, TEMPS 637

## QUAERO EMEA test — CONCEPT only (dataset never seen in training)

| System | Strict P | Strict R | **Strict F1** | Lenient F1 |
|---|---|---|---|---|
| CamemBERT-bio (linking) | 58.1 ± 1.5 | 33.7 ± 1.4 | **42.7 ± 1.5** | 72.6 ± 0.4 |
| CamemBERT-bio (13-type → mapped) | 59.5 ± 0.5 | 35.1 ± 1.3 | **44.2 ± 1.1** | 71.0 ± 0.8 |
| DoctoBERT (linking) | 58.3 ± 0.9 | 30.6 ± 1.0 | **40.1 ± 1.0** | 69.9 ± 0.3 |
| DoctoBERT (13-type → mapped) | 58.6 ± 1.8 | 32.8 ± 0.8 | **42.0 ± 1.0** | 69.8 ± 1.3 |
| TransBERT-bio (linking) | 56.3 ± 2.3 | 30.7 ± 0.3 | **39.7 ± 0.8** | 69.6 ± 0.9 |
| TransBERT-bio (13-type → mapped) | 58.4 ± 1.5 | 33.4 ± 1.5 | **42.5 ± 1.3** | 70.0 ± 1.5 |
| camembert-bio-gliner zero-shot (thr 0.25 tuned on DEFT2021 val) | 68.9 | 35.4 | **46.8** | 63.1 |
| camembert-bio-gliner zero-shot (thr 0.50 fixed) | 70.0 | 19.7 | **30.7** | 42.7 |

## QUAERO MEDLINE test — CONCEPT only (dataset never seen in training)

| System | Strict P | Strict R | **Strict F1** | Lenient F1 |
|---|---|---|---|---|
| CamemBERT-bio (linking) | 48.3 ± 2.4 | 31.0 ± 1.7 | **37.8 ± 2.0** | 83.0 ± 1.1 |
| CamemBERT-bio (13-type → mapped) | 50.0 ± 0.8 | 33.7 ± 1.2 | **40.2 ± 0.9** | 82.6 ± 0.2 |
| DoctoBERT (linking) | 49.2 ± 1.2 | 31.3 ± 1.3 | **38.3 ± 1.3** | 83.4 ± 0.1 |
| DoctoBERT (13-type → mapped) | 50.9 ± 0.8 | 33.2 ± 0.0 | **40.2 ± 0.2** | 82.1 ± 0.8 |
| TransBERT-bio (linking) | 47.1 ± 1.1 | 30.0 ± 1.4 | **36.7 ± 1.4** | 81.4 ± 1.0 |
| TransBERT-bio (13-type → mapped) | 49.8 ± 0.7 | 32.4 ± 0.2 | **39.2 ± 0.1** | 80.9 ± 0.7 |
| camembert-bio-gliner zero-shot (thr 0.25 tuned on DEFT2021 val) | 61.8 | 40.3 | **48.8** | 74.1 |
| camembert-bio-gliner zero-shot (thr 0.50 fixed) | 67.2 | 32.4 | **43.7** | 63.8 |
