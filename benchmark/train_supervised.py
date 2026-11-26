"""Supervised baseline: fine-tune a French (biomedical) BERT for token classification (DrBenchmark-style).

Trains on the train split, keeps the epoch with the best strict micro-F1 on
validation, and reports on test with the same entity-level metrics as the GLiNER eval.

    python benchmark/train_supervised.py --benchmark deft2021 --seed 1 [--model doctobert]
    python benchmark/train_supervised.py --benchmark deft2021 --schema linking   # CONCEPT/MESURE/TEMPS/LATERALITE

With --schema linking, results and checkpoints go to results/linking/ and checkpoints/linking/.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data import BENCHMARKS, ROOT, bio_to_spans, entity_types, evaluate, load_split
from linking_schema import load_linking_split

MODELS = {  # --model key (also the results/checkpoint file prefix) -> Hugging Face id
    "camembert-bio": "almanach/camembert-bio-base",
    "doctobert": "doctolib-lab/doctobert-fr-base",
    "transbert": "jknafou/TransBERT-bio-fr",
    "doctomodernbert": "doctolib-lab/doctomodernbert-fr-base",
}
RESULTS_DIR = ROOT / "benchmark" / "results"
CKPT_DIR = ROOT / "benchmark" / "checkpoints"


class TokenDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, label2id, max_length=512):
        self.items, self.word_ids = [], []
        for ex in examples:
            enc = tokenizer(ex["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
            word_ids = enc.word_ids()
            labels, prev = [], None
            for w in word_ids:
                # Label only the first sub-token of each word.
                labels.append(-100 if w is None or w == prev else label2id[ex["tags"][w]])
                prev = w
            enc["labels"] = labels
            self.items.append(dict(enc))
            self.word_ids.append(word_ids)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def decode(logits_batch, dataset: TokenDataset, examples, id2label) -> list[set]:
    """Map first-sub-token predictions back to word-level BIO, then to spans."""
    out = []
    for logits, word_ids, ex in zip(logits_batch, dataset.word_ids, examples):
        tags, prev = ["O"] * len(ex["tokens"]), None
        for pos, w in enumerate(word_ids):
            if w is not None and w != prev:
                tags[w] = id2label[int(np.argmax(logits[pos]))]
            prev = w
        out.append(bio_to_spans(tags))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, choices=list(BENCHMARKS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default="camembert-bio", choices=list(MODELS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--schema", default="original", choices=["original", "linking"])
    args = parser.parse_args()
    set_seed(args.seed)
    base_model = MODELS[args.model]

    loader = load_split if args.schema == "original" else load_linking_split
    results_dir = RESULTS_DIR if args.schema == "original" else RESULTS_DIR / "linking"
    ckpt_dir = CKPT_DIR if args.schema == "original" else CKPT_DIR / "linking"
    train, tag_names = loader(args.benchmark, "train")
    val, _ = loader(args.benchmark, "validation")
    test, _ = loader(args.benchmark, "test")
    types = entity_types(tag_names)
    label2id = {t: i for i, t in enumerate(tag_names)}
    id2label = {i: t for t, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        base_model, num_labels=len(tag_names), id2label=id2label, label2id=label2id
    )
    train_ds, val_ds, test_ds = (TokenDataset(x, tokenizer, label2id) for x in (train, val, test))

    def compute_metrics(eval_pred):
        logits, _ = eval_pred
        pred = decode(logits, val_ds, val, id2label)
        return {"strict_f1": evaluate([ex["spans"] for ex in val], pred, types)["strict"]["micro"]["f1"]}

    run_name = f"{args.model}_{args.benchmark}_seed{args.seed}"
    training_args = TrainingArguments(
        output_dir=str(ckpt_dir / run_name),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=32,
        weight_decay=0.01,
        warmup_steps=0.1,  # float = fraction of total steps (transformers>=5)
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,  # no optimizer state: checkpoints are only used for inference
        load_best_model_at_end=True,
        metric_for_best_model="strict_f1",
        greater_is_better=True,
        seed=args.seed,
        fp16=torch.cuda.is_available(),
        report_to=[],
        logging_strategy="epoch",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # compute_metrics is bound to the validation set; disable it for test prediction.
    trainer.compute_metrics = None
    t0 = time.perf_counter()
    logits = trainer.predict(test_ds).predictions
    elapsed = time.perf_counter() - t0
    metrics = evaluate([ex["spans"] for ex in test], decode(logits, test_ds, test, id2label), types)

    best_val = trainer.state.best_metric
    result = {
        "model": f"{base_model} fine-tuned (supervised)",
        "benchmark": args.benchmark,
        "schema": args.schema,
        "seed": args.seed,
        "hyperparameters": vars(args),
        "best_val_strict_f1": best_val,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "test_sentences": len(test),
        "test_seconds": elapsed,
        "metrics": metrics,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{run_name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    m = metrics["strict"]["micro"]
    print(f"{run_name}: val F1={best_val:.3f}  test strict P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")


if __name__ == "__main__":
    main()
