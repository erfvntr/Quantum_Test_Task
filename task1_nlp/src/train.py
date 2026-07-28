# Imports

# numpy: argmax over logits to pick the predicted label id per token
# evaluate: loads the seqeval (entity-level precision/recall/F1)
# datasets.load_dataset: reads jsonl into a DatasetDict
# transformers: tokenizer, token-classification model, Trainer loop and the padding collator
# pathlib: build file paths relative to this script

import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, DataCollatorForTokenClassification)
from pathlib import Path


# Paths

BASE = Path(__file__).resolve().parent    
DATA_DIR = BASE.parent / "data"     
MODEL = "roberta-base" # pretrained model to fine-tune
OUTPUT_DIR = str(BASE.parent / "models" / "ner-mountains")

# Load the three jsonl splits
try:
    ds = load_dataset("json", data_files={
        "train": str(DATA_DIR / "train.jsonl"),
        "validation": str(DATA_DIR / "val.jsonl"),
        "test": str(DATA_DIR / "test.jsonl"),
    })
except FileNotFoundError:
    raise SystemExit(f"Dataset not found in {DATA_DIR}")


# label2id turns a tag name into its number 
# id2label does the reverse  so predictions become readable tags again
label2id = {"O": 0, "B-MOUNT": 1, "I-MOUNT": 2}
id2label = {v: k for k, v in label2id.items()}


# Tokenizer converts words into the subword ids the model expects 
# (add_prefix_space=True is required by Roberta when input is already split into words)
tokenizer = AutoTokenizer.from_pretrained(MODEL, add_prefix_space=True)

# Tokenize words into subwords and align tags
# the first subword of a word keeps its tag, other subwords and special tokens get -100 so loss ignores them.
def tokenize_and_align(batch):
    enc = tokenizer(batch["tokens"], truncation=True, is_split_into_words=True)
    all_labels = []
    for i, tags in enumerate(batch["ner_tags"]):
        prev = None
        labels = []
        for wid in enc.word_ids(i):          
            if wid is None or wid == prev:   
                labels.append(-100)
            else:
                labels.append(label2id[tags[wid]])
            prev = wid
        all_labels.append(labels)
    enc["labels"] = all_labels
    return enc

# Apply alignment to all splits,drop original columns, keeping only model inputs
tokenized = ds.map(tokenize_and_align, batched=True, remove_columns=ds["train"].column_names)

# Roberta with a token-classification sized to labels 
model = AutoModelForTokenClassification.from_pretrained(
    MODEL, num_labels=3, id2label=id2label, label2id=label2id)


# Metric used inside compute_metrics below
seqeval = evaluate.load("seqeval")


# Turns logits into predicted ids, drops the -100 positions from predictions, 
# maps ids back to tag strings and asks seqeval for precision/recall/F1
def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=-1)
    true = [[id2label[l] for l in row if l != -100] for row in p.label_ids]
    pred = [[id2label[pr] for pr, l in zip(prow, lrow) if l != -100]
            for prow, lrow in zip(preds, p.label_ids)]
    r = seqeval.compute(predictions=pred, references=true)
    return {"precision": r["overall_precision"], "recall": r["overall_recall"], "f1": r["overall_f1"]}

# Evaluate and checkpoint every epoch, then reload the checkpoint with the best validation F1
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=4,
    eval_strategy="epoch",              
    save_strategy="epoch",
    load_best_model_at_end=True,        
    metric_for_best_model="f1",
    save_total_limit=1,                
    logging_steps=20,
    report_to="none",
)

# Trainer ties together model, args, train/val sets, metrics, and the collator that pads each batch
trainer = Trainer(
    model=model, args=args,
    train_dataset=tokenized["train"], eval_dataset=tokenized["validation"],
    data_collator=DataCollatorForTokenClassification(tokenizer),
    processing_class=tokenizer, compute_metrics=compute_metrics,
)

# Train, report the final score on the test split,  save the model and tokenizer for inference
if __name__ == "__main__":
    trainer.train()
    print(trainer.evaluate(tokenized["test"]))   # final score on held-out (unseen) mountains
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved in {OUTPUT_DIR}")