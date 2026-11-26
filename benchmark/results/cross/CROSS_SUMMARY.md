## A. Same schema, new domain (QUAERO, all 10 types)

### Test set: EMEA

| System | Trained on | Strict P | Strict R | Strict F1 | Lenient F1 |
|---|---|---|---|---|---|
| CamemBERT-bio fine-tuned | MEDLINE | 58.1 ± 1.4 | 59.8 ± 0.9 | **59.0 ± 1.1** | 73.4 ± 1.5 |
| DoctoBERT fine-tuned | MEDLINE | 62.1 ± 1.1 | 61.5 ± 0.7 | **61.8 ± 0.9** | 76.5 ± 1.6 |
| TransBERT-bio fine-tuned | MEDLINE | 62.9 ± 1.4 | 60.6 ± 1.1 | **61.7 ± 0.7** | 75.6 ± 1.4 |
| camembert-bio-gliner zero-shot (thr 0.10, tuned on target val) | — | 50.7 | 45.6 | **48.0** | 58.5 |
| camembert-bio-gliner zero-shot (thr 0.50, fixed) | — | 58.3 | 25.1 | **35.1** | 45.3 |

### Test set: MEDLINE

| System | Trained on | Strict P | Strict R | Strict F1 | Lenient F1 |
|---|---|---|---|---|---|
| CamemBERT-bio fine-tuned | EMEA | 47.5 ± 2.1 | 51.8 ± 1.2 | **49.6 ± 1.6** | 67.2 ± 1.1 |
| DoctoBERT fine-tuned | EMEA | 56.1 ± 1.3 | 55.1 ± 1.4 | **55.6 ± 0.7** | 72.7 ± 1.0 |
| TransBERT-bio fine-tuned | EMEA | 53.5 ± 1.7 | 51.2 ± 2.3 | **52.3 ± 0.4** | 68.4 ± 0.6 |
| camembert-bio-gliner zero-shot (thr 0.15, tuned on target val) | — | 47.2 | 43.6 | **45.4** | 62.5 |
| camembert-bio-gliner zero-shot (thr 0.50, fixed) | — | 57.2 | 31.4 | **40.6** | 54.3 |

## B. New dataset, 4 shared types (DISO, ANAT, CHEM, PROC)

### Test set: DEFT2021

| System | Trained on | Strict P | Strict R | Strict F1 | Lenient F1 |
|---|---|---|---|---|---|
| CamemBERT-bio fine-tuned | EMEA | 27.7 ± 0.9 | 39.1 ± 0.6 | **32.4 ± 0.5** | 62.0 ± 1.1 |
| CamemBERT-bio fine-tuned | MEDLINE | 27.9 ± 2.4 | 39.6 ± 2.5 | **32.8 ± 2.5** | 62.8 ± 1.4 |
| DoctoBERT fine-tuned | EMEA | 30.8 ± 0.9 | 38.6 ± 2.4 | **34.2 ± 1.4** | 63.0 ± 1.5 |
| DoctoBERT fine-tuned | MEDLINE | 29.6 ± 0.7 | 40.5 ± 1.4 | **34.2 ± 0.9** | 63.6 ± 1.3 |
| TransBERT-bio fine-tuned | EMEA | 30.5 ± 2.0 | 36.9 ± 1.0 | **33.4 ± 1.2** | 60.4 ± 1.1 |
| TransBERT-bio fine-tuned | MEDLINE | 27.7 ± 0.9 | 36.7 ± 0.5 | **31.6 ± 0.7** | 60.7 ± 0.6 |
| camembert-bio-gliner zero-shot (thr 0.25, tuned on target val) | — | 41.4 | 45.4 | **43.3** | 61.4 |
| camembert-bio-gliner zero-shot (thr 0.50, fixed) | — | 45.1 | 39.7 | **42.2** | 57.0 |
| CamemBERT-bio fine-tuned *(in-domain reference)* | DEFT2021 | 68.7 ± 0.3 | 69.1 ± 0.3 | **68.9 ± 0.2** | 86.4 ± 0.1 |
| DoctoBERT fine-tuned *(in-domain reference)* | DEFT2021 | 70.1 ± 0.3 | 71.7 ± 0.1 | **70.9 ± 0.2** | 87.8 ± 0.3 |
| TransBERT-bio fine-tuned *(in-domain reference)* | DEFT2021 | 68.0 ± 0.4 | 69.3 ± 0.5 | **68.6 ± 0.3** | 87.0 ± 0.2 |

### Test set: EMEA

| System | Trained on | Strict P | Strict R | Strict F1 | Lenient F1 |
|---|---|---|---|---|---|
| CamemBERT-bio fine-tuned | DEFT2021 | 51.0 ± 2.1 | 35.4 ± 1.8 | **41.8 ± 1.9** | 63.1 ± 1.5 |
| CamemBERT-bio fine-tuned | MEDLINE | 58.7 ± 2.7 | 62.6 ± 0.6 | **60.6 ± 1.6** | 75.5 ± 1.7 |
| DoctoBERT fine-tuned | DEFT2021 | 48.2 ± 2.0 | 31.9 ± 1.5 | **38.4 ± 1.7** | 61.7 ± 1.7 |
| DoctoBERT fine-tuned | MEDLINE | 64.1 ± 0.4 | 62.0 ± 1.1 | **63.0 ± 0.8** | 79.0 ± 1.5 |
| TransBERT-bio fine-tuned | DEFT2021 | 51.3 ± 2.5 | 34.7 ± 2.2 | **41.4 ± 2.2** | 64.3 ± 1.9 |
| TransBERT-bio fine-tuned | MEDLINE | 64.8 ± 2.6 | 61.8 ± 1.4 | **63.2 ± 1.0** | 77.7 ± 1.2 |
| camembert-bio-gliner zero-shot (thr 0.10, tuned on target val) | — | 65.6 | 48.7 | **55.9** | 67.5 |
| camembert-bio-gliner zero-shot (thr 0.50, fixed) | — | 68.9 | 26.7 | **38.5** | 49.3 |
| CamemBERT-bio fine-tuned *(in-domain reference)* | EMEA | 67.1 ± 0.9 | 73.4 ± 0.9 | **70.1 ± 0.9** | 82.7 ± 1.2 |
| DoctoBERT fine-tuned *(in-domain reference)* | EMEA | 72.7 ± 1.6 | 72.9 ± 0.9 | **72.8 ± 0.6** | 84.6 ± 0.6 |
| TransBERT-bio fine-tuned *(in-domain reference)* | EMEA | 69.8 ± 0.8 | 70.4 ± 1.7 | **70.1 ± 0.8** | 85.3 ± 0.5 |

### Test set: MEDLINE

| System | Trained on | Strict P | Strict R | Strict F1 | Lenient F1 |
|---|---|---|---|---|---|
| CamemBERT-bio fine-tuned | DEFT2021 | 38.4 ± 0.7 | 33.1 ± 1.5 | **35.5 ± 1.1** | 63.7 ± 0.1 |
| CamemBERT-bio fine-tuned | EMEA | 49.7 ± 2.0 | 55.8 ± 1.4 | **52.6 ± 1.7** | 72.1 ± 0.8 |
| DoctoBERT fine-tuned | DEFT2021 | 42.2 ± 0.9 | 35.4 ± 0.2 | **38.5 ± 0.4** | 66.6 ± 0.3 |
| DoctoBERT fine-tuned | EMEA | 57.2 ± 1.6 | 57.9 ± 2.1 | **57.5 ± 0.8** | 76.1 ± 1.0 |
| TransBERT-bio fine-tuned | DEFT2021 | 38.9 ± 1.1 | 32.5 ± 0.2 | **35.5 ± 0.6** | 63.2 ± 1.0 |
| TransBERT-bio fine-tuned | EMEA | 54.6 ± 1.4 | 54.0 ± 2.5 | **54.2 ± 0.7** | 72.1 ± 0.3 |
| camembert-bio-gliner zero-shot (thr 0.15, tuned on target val) | — | 59.0 | 45.8 | **51.5** | 70.9 |
| camembert-bio-gliner zero-shot (thr 0.50, fixed) | — | 65.0 | 32.8 | **43.5** | 58.2 |
| CamemBERT-bio fine-tuned *(in-domain reference)* | MEDLINE | 57.6 ± 0.4 | 62.3 ± 1.7 | **59.8 ± 0.6** | 78.4 ± 0.5 |
| DoctoBERT fine-tuned *(in-domain reference)* | MEDLINE | 62.0 ± 0.7 | 65.8 ± 0.9 | **63.9 ± 0.7** | 81.3 ± 0.6 |
| TransBERT-bio fine-tuned *(in-domain reference)* | MEDLINE | 59.8 ± 0.2 | 63.3 ± 0.7 | **61.5 ± 0.4** | 79.4 ± 0.5 |
