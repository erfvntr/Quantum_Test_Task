import os
import argparse
import cv2 # read images, resize, RANSAC homography
import numpy as np  # array math, masks, scale factors
import torch # tensor conversion for the model input
from train import load_matcher, DEFAULT_WEIGHTS, PROJECT_ROOT  # reuse the LoFTR wrapper  and paths

TARGET_SIZE = 2048   # long side each image is resized to before matching

def preprocess(path, target=TARGET_SIZE):
    """Load an image and turn into a LoFTR-ready tensor

    Reads grayscale, rescales so the long side ~ target, snaps dims to a multiple of 8, normalizes to 
    a (1, 1, H, W) float tensor in [0, 1]
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    scale = target / max(h, w)
    new_w, new_h = (int(w * scale) // 8) * 8, (int(h * scale) // 8) * 8
    resized = cv2.resize(img, (new_w, new_h))
    tensor = torch.from_numpy(resized)[None, None].float() / 255.0
    scale_back = np.array([w / new_w, h / new_h])
    return tensor, scale_back


def filter_ransac(kpts0, kpts1, thresh=3.0):
    """
    LoFTR gives correspondences and some wrong. RANSAC fits a homography and flags inliers. 
    Needs >=4 points to run, returns a boolean inlier mask
    """
    if len(kpts0) < 4:
        return np.zeros(len(kpts0), bool)
    _, mask = cv2.findHomography(kpts0, kpts1, cv2.RANSAC, thresh)
    return mask.ravel().astype(bool)


def match_pair(path0, path1, weights=DEFAULT_WEIGHTS, conf_thresh=0.5,
               min_matches=30, min_ratio=0.4):
    """Matching pipeline for image pairs

    Stage 1 load the matcher and preprocess images
    Stage 2  run LoFTR, drop low-confidence matches, rescale remaining keypoints back to original resolution
    Stage 3  RANSAC-verify, a pair counts as matched if it has enough inliers (>= min_matches) AND 
    a clean inlier ratio (>= min_ratio). Returns keypoints,  inlier mask, counts, ratio, the boolean verdict
    """
    matcher = load_matcher(weights)
    img0, scale0 = preprocess(path0)
    img1, scale1 = preprocess(path1)

    out = matcher.match(img0, img1)
    keep = out["confidence"] >= conf_thresh
    kpts0 = out["keypoints0"][keep] * scale0
    kpts1 = out["keypoints1"][keep] * scale1

    n_before = len(kpts0)
    mask = filter_ransac(kpts0, kpts1)
    n_after = int(mask.sum())
    ratio = n_after / n_before if n_before else 0.0
    matched = n_after >= min_matches and ratio >= min_ratio

    return {
        "keypoints0": kpts0,
        "keypoints1": kpts1,
        "inlier_mask": mask,
        "num_matches": n_after,
        "num_before_ransac": n_before,
        "inlier_ratio": ratio,
        "matched": matched,
    }


if __name__ == "__main__":
    # Match two given images or a random pair from data/images/ if none are passed
    import glob, random

    parser = argparse.ArgumentParser(description="Match two satellite images across seasons.")
    parser.add_argument("img0", nargs="?")
    parser.add_argument("img1", nargs="?")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()

    if not args.img0 or not args.img1:
        images = glob.glob(os.path.join(PROJECT_ROOT, "data", "images", "*.png"))
        args.img0, args.img1 = random.sample(images, 2)
        print(f"Random pair:\n  {os.path.basename(args.img0)}\n  {os.path.basename(args.img1)}") 
        result = match_pair(args.img0, args.img1, weights=args.weights, conf_thresh=args.conf)
        print(f"matched={result['matched']}  inliers={result['num_matches']}  ratio={result['inlier_ratio']:.2f}")