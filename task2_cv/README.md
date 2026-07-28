# Quantum_Task_2: Sentinel-2 Image Matching

## Goal
Match satellite images of the same place taken in different seasons, find the same ground features despite snow, vegetation, lighting changes. The algorithm must be robust to seasonal shifts

## Input / Output
* Input: 2 satellite imagesof the same tile, from different seasons
* Output: matched keypoints between them, a geometric-verification verdict and match

statistics:
```
  matched=True  inliers=1313  ratio=0.99
```

## Model
For the task was used LoFTR ("outdoor" weights):
* LoFTR skips separate keypoint detection and produces dense correspondences directly from image context, which is more robust to seasonal change
* It is used pretrained, with no fine-tuning. LoFTR was trained on ground-level photos, not satellite, so this is out-of-domain transfer.

There is no training step, train.py builds the matcher and caches the pretrained weights


## Pipeline
1. Preprocess: read grayscale, resize to 2048 px, snap dimensions to a multiple of 8, normalize to a (1,1,H,W)
2. Match: run LoFTR, keep correspondences above a confidence threshold
3. Visualization: RANSAC homography keeps only inliers, the pair is matched if it has enough inliers and a clean inlier ratio


## Data 
Full process in notebooks/data_creation.ipynb. In short:
1. Source: Kaggle **isaienkov/deforestation-in-ukraine** (Sentinel-2)
2. One tile: matching requires the same place over time. 36UYA has the richest, most season coverage
3. No-data filtering: Sentinel-2 have black fill triangles, scenes with <70% valid pixels are dropped
4. Season selection: keep the cleanest 1-2 scenes per season (7 in total, winter passed with 1)
5. Season pairs: all image pairs from different seasons saved into pairs.json

Artifacts in data/: images/ (selected PNGs), pairs.json, loftr_outdoor.pth (weights)
Data also in here: https://drive.google.com/drive/folders/18tRkoyfs0cScJ4NLQcBCwvtbaV4OCtPd?usp=sharing


## Model weights
https://drive.google.com/drive/folders/1My86cv9RnKv6sS5HzRRf5R5rEiA9oMgo?usp=sharing 


## Project structure

*  data/        images/, pairs.json, loftr_outdoor.pth
*  notebooks/   data_creation.ipynb, demo_notebook.ipynb
*  src/         train.py, inference.py
*  README - project documaentation and explaination
*  requirements.txt - all external libraries that should be downloaded for the task


## Setup
git clone https://github.com/erfvntr/Quantum_Test_Task.git

cd Quantum_Test_Task/task2_cv

pip install -r requirements.txt


## Run

1. Build the matcher weights (optional, weights are already in data/):

python src/train.py

2. Inference:

You have 2 options how to match a pair:

python src/inference.py data/images/winter_20160212.png data/images/summer_20160621.png
python src/inference.py            # random pair from data/images/                                                 

## Demo notebook:

jupyter notebook notebooks/demo_notebook.ipynb
