## Overall (test set, micro-averaged)

| Benchmark | System | Strict P | Strict R | Strict F1 | Lenient F1 | Macro F1 (strict) |
|---|---|---|---|---|---|---|
| deft2021 | CamemBERT-bio fine-tuned | 63.5 ± 0.3 | 64.8 ± 0.5 | **64.2 ± 0.3** | 80.3 ± 0.2 | 58.5 ± 0.3 |
| deft2021 | DoctoBERT fine-tuned | 65.8 ± 0.4 | 67.6 ± 0.3 | **66.7 ± 0.3** | 82.5 ± 0.4 | 61.3 ± 0.2 |
| deft2021 | TransBERT-bio fine-tuned | 63.6 ± 0.4 | 65.0 ± 0.6 | **64.3 ± 0.1** | 81.3 ± 0.1 | 58.3 ± 0.5 |
| deft2021 | DoctoModernBERT fine-tuned | 61.0 ± 0.5 | 65.1 ± 0.2 | **63.0 ± 0.4** | 81.2 ± 0.2 | 56.9 ± 0.8 |
| deft2021 | camembert-bio-gliner (zero-shot) | 30.6 | 34.4 | **32.4** | 44.7 | 28.6 |
| deft2021 | finemed-entity-extractor-fr (zero-shot) | 22.3 | 20.5 | **21.3** | 26.3 | 13.0 |
| deft2021 | gliner2-fr-biomed-v3c (zero-shot) | 25.1 | 28.0 | **26.4** | 41.3 | 25.9 |
| quaero_emea | CamemBERT-bio fine-tuned | 65.1 ± 0.6 | 68.7 ± 0.5 | **66.8 ± 0.6** | 78.4 ± 1.6 | 46.0 ± 1.8 |
| quaero_emea | DoctoBERT fine-tuned | 70.6 ± 1.3 | 68.9 ± 2.4 | **69.7 ± 1.7** | 81.8 ± 1.6 | 54.3 ± 6.0 |
| quaero_emea | TransBERT-bio fine-tuned | 67.6 ± 1.9 | 66.5 ± 1.0 | **67.0 ± 0.4** | 81.8 ± 0.9 | 54.7 ± 1.4 |
| quaero_emea | DoctoModernBERT fine-tuned | 65.8 ± 0.7 | 62.9 ± 0.4 | **64.3 ± 0.6** | 79.3 ± 0.2 | 49.2 ± 1.0 |
| quaero_emea | camembert-bio-gliner (zero-shot) | 50.7 | 45.6 | **48.0** | 58.5 | 35.6 |
| quaero_emea | finemed-entity-extractor-fr (zero-shot) | 49.6 | 36.6 | **42.1** | 59.2 | 26.4 |
| quaero_emea | gliner2-fr-biomed-v3c (zero-shot) | 48.8 | 34.4 | **40.4** | 54.3 | 27.1 |
| quaero_medline | CamemBERT-bio fine-tuned | 56.2 ± 0.5 | 59.6 ± 0.9 | **57.9 ± 0.6** | 74.6 ± 0.3 | 42.9 ± 2.2 |
| quaero_medline | DoctoBERT fine-tuned | 60.9 ± 1.3 | 64.4 ± 0.7 | **62.6 ± 0.9** | 78.0 ± 0.8 | 52.5 ± 1.8 |
| quaero_medline | TransBERT-bio fine-tuned | 59.0 ± 0.1 | 61.3 ± 0.6 | **60.1 ± 0.2** | 76.1 ± 0.4 | 49.0 ± 0.4 |
| quaero_medline | DoctoModernBERT fine-tuned | 58.9 ± 0.8 | 59.4 ± 0.6 | **59.1 ± 0.5** | 76.6 ± 0.5 | 44.4 ± 0.7 |
| quaero_medline | camembert-bio-gliner (zero-shot) | 47.2 | 43.6 | **45.4** | 62.5 | 34.4 |
| quaero_medline | finemed-entity-extractor-fr (zero-shot) | 45.4 | 42.7 | **44.0** | 64.4 | 29.3 |
| quaero_medline | gliner2-fr-biomed-v3c (zero-shot) | 47.6 | 36.3 | **41.2** | 57.4 | 29.5 |

## Per type, strict F1 — deft2021

| Type | Support | CamemBERT-bio fine-tuned | DoctoBERT fine-tuned | TransBERT-bio fine-tuned | DoctoModernBERT fine-tuned | camembert-bio-gliner (zero-shot) | finemed-entity-extractor-fr (zero-shot) | gliner2-fr-biomed-v3c (zero-shot) |
|---|---|---|---|---|---|---|---|---|
| sosy | 2092 | 66.5 ± 0.3 | 68.1 ± 1.1 | 66.4 ± 0.5 | 65.2 ± 0.4 | 27.2 | 4.0 | 27.3 |
| examen | 826 | 75.5 ± 0.7 | 77.0 ± 0.3 | 75.5 ± 0.5 | 75.2 ± 0.8 | 63.0 | 46.5 | 53.6 |
| traitement | 600 | 59.9 ± 0.9 | 63.0 ± 1.4 | 60.0 ± 0.8 | 54.3 ± 1.0 | 31.8 | 5.2 | 0.0 |
| substance | 587 | 70.8 ± 0.5 | 75.7 ± 0.7 | 71.7 ± 0.6 | 72.7 ± 1.3 | 42.3 | 58.2 | 13.6 |
| moment | 321 | 60.2 ± 1.1 | 61.9 ± 1.0 | 60.0 ± 0.3 | 57.0 ± 0.3 | 1.1 | 0.0 | 14.6 |
| pathologie | 229 | 45.9 ± 1.6 | 49.0 ± 0.8 | 45.4 ± 2.3 | 41.6 ± 1.2 | 23.2 | 15.4 | 25.0 |
| anatomie | 195 | 18.5 ± 2.2 | 24.7 ± 2.4 | 21.5 ± 2.5 | 19.9 ± 2.3 | 18.5 | 20.0 | 12.4 |
| valeur | 129 | 25.9 ± 0.2 | 25.9 ± 3.5 | 21.5 ± 2.7 | 16.1 ± 4.4 | 19.8 | 2.3 | 5.8 |
| duree | 125 | 64.0 ± 0.5 | 67.5 ± 1.0 | 61.8 ± 1.7 | 60.4 ± 3.9 | 6.4 | 0.0 | 8.9 |
| dose | 119 | 67.5 ± 3.0 | 69.4 ± 2.6 | 68.4 ± 0.9 | 71.4 ± 1.1 | 31.1 | 0.0 | 50.5 |
| date | 106 | 91.5 ± 0.7 | 93.7 ± 0.5 | 93.8 ± 0.9 | 92.9 ± 0.3 | 85.2 | 0.0 | 72.0 |
| frequence | 85 | 48.9 ± 1.9 | 53.7 ± 0.7 | 39.0 ± 4.0 | 47.3 ± 8.2 | 0.0 | 0.0 | 29.7 |
| mode | 82 | 65.9 ± 5.4 | 67.3 ± 2.3 | 73.1 ± 0.4 | 65.4 ± 4.6 | 22.2 | 17.8 | 24.0 |

## Per type, strict F1 — quaero_emea

| Type | Support | CamemBERT-bio fine-tuned | DoctoBERT fine-tuned | TransBERT-bio fine-tuned | DoctoModernBERT fine-tuned | camembert-bio-gliner (zero-shot) | finemed-entity-extractor-fr (zero-shot) | gliner2-fr-biomed-v3c (zero-shot) |
|---|---|---|---|---|---|---|---|---|
| CHEM | 762 | 75.6 ± 2.0 | 76.9 ± 1.4 | 71.8 ± 1.6 | 70.8 ± 1.5 | 67.2 | 61.4 | 57.1 |
| DISO | 282 | 67.7 ± 0.7 | 69.8 ± 5.5 | 68.5 ± 0.1 | 57.1 ± 1.8 | 50.0 | 42.2 | 45.4 |
| LIVB | 239 | 84.8 ± 1.6 | 80.3 ± 3.6 | 80.2 ± 2.2 | 84.0 ± 1.2 | 45.4 | 14.6 | 38.6 |
| PROC | 228 | 60.1 ± 1.8 | 65.9 ± 1.5 | 67.5 ± 2.9 | 64.2 ± 4.6 | 33.4 | 27.0 | 0.0 |
| ANAT | 86 | 63.0 ± 3.0 | 64.2 ± 2.9 | 66.9 ± 3.9 | 52.1 ± 4.8 | 43.7 | 63.3 | 37.8 |
| DEVI | 76 | 21.2 ± 11.8 | 41.0 ± 19.4 | 17.4 ± 5.1 | 25.3 ± 5.0 | 51.8 | 38.8 | 33.5 |
| PHYS | 73 | 45.5 ± 2.7 | 51.6 ± 4.6 | 55.0 ± 2.5 | 57.9 ± 1.8 | 23.1 | 9.7 | 10.4 |
| OBJC | 49 | 15.2 ± 2.0 | 17.8 ± 2.7 | 19.0 ± 5.7 | 7.2 ± 4.7 | 14.3 | 0.0 | 6.2 |
| PHEN | 29 | 0.0 ± 0.0 | 16.8 ± 14.6 | 22.2 ± 4.7 | 21.7 ± 1.0 | 8.9 | 7.0 | 0.0 |
| GEOG | 14 | 27.2 ± 23.6 | 58.7 ± 19.5 | 78.6 ± 7.9 | 51.7 ± 4.8 | 18.2 | 0.0 | 41.4 |

## Per type, strict F1 — quaero_medline

| Type | Support | CamemBERT-bio fine-tuned | DoctoBERT fine-tuned | TransBERT-bio fine-tuned | DoctoModernBERT fine-tuned | camembert-bio-gliner (zero-shot) | finemed-entity-extractor-fr (zero-shot) | gliner2-fr-biomed-v3c (zero-shot) |
|---|---|---|---|---|---|---|---|---|
| DISO | 738 | 61.6 ± 0.3 | 65.1 ± 2.0 | 61.4 ± 0.6 | 61.6 ± 1.8 | 57.8 | 54.6 | 55.2 |
| PROC | 531 | 58.4 ± 1.5 | 62.7 ± 0.4 | 61.0 ± 1.2 | 59.1 ± 1.2 | 42.1 | 42.3 | 1.1 |
| CHEM | 269 | 65.4 ± 2.5 | 69.5 ± 1.0 | 69.1 ± 0.6 | 65.5 ± 0.5 | 61.1 | 59.5 | 64.3 |
| LIVB | 263 | 70.1 ± 0.5 | 73.6 ± 2.1 | 71.8 ± 0.8 | 71.9 ± 1.8 | 51.0 | 44.6 | 44.7 |
| ANAT | 245 | 50.9 ± 1.5 | 56.2 ± 0.6 | 53.9 ± 1.3 | 53.8 ± 2.8 | 40.9 | 49.3 | 39.8 |
| PHYS | 117 | 24.6 ± 3.6 | 41.2 ± 0.6 | 37.1 ± 1.6 | 30.6 ± 1.3 | 20.6 | 11.4 | 15.0 |
| GEOG | 49 | 65.8 ± 3.9 | 70.1 ± 2.8 | 72.1 ± 2.1 | 65.9 ± 1.6 | 43.2 | 0.0 | 51.6 |
| PHEN | 40 | 0.0 ± 0.0 | 28.1 ± 5.5 | 22.5 ± 4.9 | 9.1 ± 4.4 | 4.3 | 3.9 | 2.7 |
| OBJC | 33 | 1.6 ± 2.7 | 23.6 ± 5.4 | 20.7 ± 4.1 | 11.7 ± 2.5 | 0.0 | 0.0 | 0.0 |
| DEVI | 30 | 30.7 ± 21.5 | 34.4 ± 7.0 | 20.7 ± 3.9 | 15.2 ± 3.8 | 22.7 | 27.1 | 20.8 |
