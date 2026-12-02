"""Fine-tune a multilingual encoder on the generated training sentences.

Run from the repository root after `python -m training.build_dataset`:

    python -m training.train --name e5-small-yale-v1
    python -m training.train --name quick-check --limit 2000 --epochs 1

The model is saved to training/models/<name>/ in Hugging Face format with the
same three labels as the current model, so the app and
`python -m evaluation.evaluate --model training/models/<name>` load it as is.
Run `python -m training.tune_threshold --model training/models/<name>` before
evaluating it: the default HIGH alert threshold suits only the original model.
An existing model folder is only replaced with --overwrite.

Word embeddings are frozen by default. That keeps the pretrained alignment
between Indonesian and English, which the model needs to give both languages
the same answer, and it makes CPU training faster.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluation.datasets import read_csv
from training.arguments import folder_name, int_between, new_model_dir, open_fraction, positive_int
from triage.model import MAX_TOKENS
from triage.safety import HIGH, LOW, MEDIUM

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "generated"
MODELS_DIR = HERE / "models"
DEFAULT_BASE = "intfloat/multilingual-e5-small"

# Same order as the current model: 0 LOW, 1 MEDIUM, 2 HIGH.
ID2LABEL = {0: LOW, 1: MEDIUM, 2: HIGH}
LABEL2ID = {label: index for index, label in ID2LABEL.items()}


def load(path: Path, limit: int | None, seed: int) -> list[tuple[str, int]]:
    rows = [(row["text"], LABEL2ID[row["label"]]) for row in read_csv(path)]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def batches(rows, size: int):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def encode(tokenizer, batch, max_length: int):
    texts, labels = zip(*batch)
    inputs = tokenizer(
        list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    return inputs, torch.tensor(labels)


def evaluate(model, tokenizer, rows, batch_size: int, max_length: int) -> dict:
    model.eval()
    total_loss, correct, high_total, high_caught = 0.0, 0, 0, 0
    with torch.inference_mode():
        for batch in batches(rows, batch_size):
            inputs, labels = encode(tokenizer, batch, max_length)
            output = model(**inputs, labels=labels)
            total_loss += output.loss.item() * len(batch)
            predicted = output.logits.argmax(dim=-1)
            correct += (predicted == labels).sum().item()
            is_high = labels == LABEL2ID[HIGH]
            high_total += is_high.sum().item()
            high_caught += (predicted[is_high] == LABEL2ID[HIGH]).sum().item()
    model.train()
    return {
        "loss": total_loss / len(rows),
        "accuracy": correct / len(rows),
        "high_recall": high_caught / high_total if high_total else math.nan,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, type=folder_name,
                        help="folder name under training/models/")
    parser.add_argument("--base", default=DEFAULT_BASE, help="Hugging Face model to start from")
    parser.add_argument("--epochs", type=positive_int, default=2)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--lr", type=open_fraction, default=5e-5)
    parser.add_argument("--max-length", type=int_between(16, MAX_TOKENS), default=128)
    parser.add_argument("--limit", type=positive_int,
                        help="train on a random subset, for a quick check")
    parser.add_argument("--train-embeddings", action="store_true",
                        help="also update the word embeddings (slower, may weaken bilingual alignment)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing model with the same name")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = new_model_dir(MODELS_DIR, args.name, args.overwrite)
    for path in (DATA_DIR / "train.csv", DATA_DIR / "val.csv"):
        if not path.is_file():
            raise SystemExit(f"{path} is missing. Run `python -m training.build_dataset` first.")

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train_rows = load(DATA_DIR / "train.csv", args.limit, args.seed)
    val_rows = load(DATA_DIR / "val.csv", None, args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )
    if not args.train_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train_rows) / args.batch_size)
    warmup = max(1, int(0.06 * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / warmup, max(0.0, (steps - step) / max(1, steps - warmup))),
    )

    print(f"Training {args.base} on {len(train_rows)} sentences, "
          f"{args.epochs} epochs, {steps} steps -> {out_dir}", flush=True)
    history, best_loss, start, step, saved = [], math.inf, time.time(), 0, False
    model.train()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_rows)
        for batch in batches(train_rows, args.batch_size):
            inputs, labels = encode(tokenizer, batch, args.max_length)
            loss = model(**inputs, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 100 == 0 or step == steps:
                elapsed = time.time() - start
                print(f"  step {step}/{steps}  loss {loss.item():.3f}  "
                      f"{elapsed / 60:.1f} min, about {elapsed / step * (steps - step) / 60:.0f} min left",
                      flush=True)

        scores = evaluate(model, tokenizer, val_rows, args.batch_size * 2, args.max_length)
        history.append({"epoch": epoch, **scores})
        print(f"epoch {epoch}: val loss {scores['loss']:.3f}, accuracy {scores['accuracy']:.1%}, "
              f"HIGH recall {scores['high_recall']:.1%}", flush=True)
        if scores["loss"] < best_loss:
            best_loss = scores["loss"]
            if not saved and out_dir.exists():
                # --overwrite: drop the old model only now that a new one is ready,
                # including its tuned threshold, which belongs to the old weights.
                shutil.rmtree(out_dir)
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            saved = True
            print(f"  saved to {out_dir}", flush=True)

    if not saved:
        raise SystemExit("The validation loss was never a finite number, so nothing was saved. "
                         "Try a lower --lr.")
    info = {
        "base": args.base,
        "train_sentences": len(train_rows),
        "val_sentences": len(val_rows),
        "args": vars(args),
        "history": history,
        "minutes": round((time.time() - start) / 60, 1),
    }
    (out_dir / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info["history"], indent=2))


if __name__ == "__main__":
    main()
