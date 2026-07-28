# Imports

# json for output formatting
# argparse for CLI arguments
# torch to run the model
# transformers to load the saved tokenizer and NER model
# pathlib to build the model path
import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from pathlib import Path


# Path to the saved fine-tuned model
MODEL_DIR = str(Path(__file__).resolve().parent.parent / "models" / "ner-mountains")


# Load model 
device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(device).eval()
except OSError:
    raise SystemExit(f"Model not found in {MODEL_DIR} — train it first with train.py.")

id2label = model.config.id2label


# Runs a batch of raw texts through the model and reconstructs mountain entities from BIO tags
# A B-MOUNT opens a new entity, following I-MOUNT tokens extend it, any other tag closes it
def predict(texts):
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                    return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")   
    with torch.no_grad():  
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
    preds = logits.argmax(-1).cpu() # most likely label id per token

    results = []
    for b, text in enumerate(texts):
        entities, cur = [], None
        for idx, (start, end) in enumerate(offsets[b].tolist()):
            if start == end:                            
                continue
            label = id2label[preds[b][idx].item()]
            if label == "B-MOUNT":
                if cur:                     
                    entities.append(cur)
                cur = {"name": text[start:end], "start": start, "end": end}
            elif label == "I-MOUNT" and cur:           
                cur["name"] = text[cur["start"]:end]
                cur["end"] = end
            else:                                    
                if cur:
                    entities.append(cur)
                cur = None
        if cur:       
            entities.append(cur)
        results.append({"text": text, "mountains": entities})
    return results


# 3 input modes: a file with 1 sentence per line, positional text on the command line,
# or a built-in example when nothing is passed
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="text to analyze")
    ap.add_argument("--file", help="file with one sentence per line")
    a = ap.parse_args()

    if a.file:
        texts = [ln.strip() for ln in open(a.file, encoding="utf-8") if ln.strip()]
    elif a.text:
        texts = [" ".join(a.text)]
    else:
        texts = ["We could see Mount Everest and K2 from the ridge."]

    print(json.dumps(predict(texts), ensure_ascii=False, indent=2))