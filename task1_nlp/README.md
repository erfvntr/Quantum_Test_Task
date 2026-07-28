# Task_1_NER: Mountain Name Recognition

## Goal
Train a Named Entity Recognition model that identifies mountain names inside text. The only entity type is a mountain / peak / volcano (BIO tags: B-MOUNT, I-MOUNT, O)

## Input / Output
* Input: a raw English sentence
* Output: the detected mountain spans with their character offsets:

```json
  {"text": "...", "mountains": [{"name": "Mount Everest", "start": 13, "end": 26},
                                {"name": "K2", "start": 31, "end": 33}]}
```

## Model used
Full code of training a model is in src/train.py. For the task of token classification was used fine-tuned roberta-base:
*  Transformer encoders are the standard baseline for NER. They read each token in the context of the whole sentence
*  RoBERTa, unlike the standard BERT model, trained on more data with a better procedure, and a bit stronger on token-level tasks
* base (not large): faster to fine-tune, fits the time budget, also the dataset is small enough that large would mostly add training time, not accuracy

## Data
Full pipeline is documented in notebooks/data_creation.ipynb. In short:
1. Mountain list scraped from Wikipedia "List of mountains by elevation", keeping peaks between 4000–8000 m (599 names). 
2. Sentence generation using an LLM (ChatGPT) wrote2 positive sentences per mountain plus negatives (1 per 2 positives). Negatives contain other proper nouns — rivers, cities, people, so the model must use context
3. BIO labeling: each sentence is tokenized and tagged by longest-match against the mountain list
4. Split data to  test, val, train. 

Artifacts in data/: mountains_ner.json (generated sentences), train/val/test.jsonl (tokenized  and BIO)

## Results
Scores on the test split: precision / recall / F1 ≈ 1.00. The near-perfect score reflects how clean and templated the synthetic data is and for it`s better to create more realistic dataset witjout using LLM

## Model weights

Model weights for this model is too heavy for GitHub, if you do not want to train this model, you can download model artifacts via the link and put it into models/:

https://drive.google.com/drive/folders/1NcdwM91BQ0Md8eOWKvvjzSGgrASH7q-r?usp=sharing 

## Project structure

*  data/   mountains_ner.json (raw generated sentences), train/val/test.jsonl (model-ready tokenized splits)
*  notebooks/ data_creation.ipynb (turns each mountains_ner.json record into a .jsonl line), demo.ipynb(demonstration and evaluation)
*  src/  train.py (fine-tunes roberta, saves the finished model), inference.py (loads the saved model and takes text as input, returns the detected mountains with character offsets)
*  models/ all artifacts of a model
*  README - project documaentation and explaination
*  requirements.txt - all external libraries that should be downloaded for the task
 

## Setup
git clone https://github.com/erfvntr/Quantum_Test_Task.git

cd Quantum_Test_Task/task1_nlp

pip install -r requirements.txt


## Run

1. Train (or use the model artifacts in models/ner-mountains/):

python src/train.py

2. Inference:

You have 3 options how to write your text with mountains to check:

*  python src/inference.py "We could see Mount Everest from the ridge"  
*  python src/inference.py --file sentences.txt                                  
*  python src/inference.py (default sentence)                                                  

## Demo notebook:

jupyter notebook notebooks/demo.ipynb
