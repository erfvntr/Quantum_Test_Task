# Imports 

# os for building weight paths (PROJECT_ROOT, DEFAULT_WEIGHTS), create dirs, check file exists
# argparse for parsing --out when the script is run standalone
# torch for picking GPU/CPU, run no-grad inference, save/load model weights
# kornia.feature for pretrained detector-free matcher, robust to seasonal appearance changes
import os
import argparse
import torch
from kornia.feature import LoFTR


# PROJECT_ROOT points to the repo root and DEFAULT_WEIGHTS is where we save the LoFTR
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(PROJECT_ROOT, "data", "loftr_outdoor.pth")


class SeasonalMatcher:
    # Wrapper around pretrained LoFTR for matching satellite images across seasons

    def __init__(self, weights="outdoor", device=None):
        """Build the matcher from a pretrained LoFTR variant
        
        Stage 1 — pick device 
        Stage 2 — load the pretrained network and switch to eval mode
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.model = LoFTR(pretrained=weights).to(self.device).eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load pretrained LoFTR '{weights}': {e}") from e

    @torch.no_grad()
    def match(self, img0, img1):
        # Run the forward pass and return matched keypoints 

        try:
            out = self.model({"image0": img0.to(self.device), "image1": img1.to(self.device)})
        except RuntimeError as e:
            raise RuntimeError(f"LoFTR forward pass failed: {e}") from e
        return {
            "keypoints0": out["keypoints0"].cpu().numpy(),
            "keypoints1": out["keypoints1"].cpu().numpy(),
            "confidence": out["confidence"].cpu().numpy(),
        }

    def save(self, path):
        # Persist the model weights to disk
        
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(self.model.state_dict(), path)
        except OSError as e:
            raise OSError(f"Could not write weights to '{path}': {e}") from e


def load_matcher(weights_path=DEFAULT_WEIGHTS, device=None):
    """Rebuild a SeasonalMatcher from a local checkpoint

    Stage 1 — pick device.
    Stage 2 — build an empty LoFTR (pretrained=None) and load our own state_dict.

    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    matcher = SeasonalMatcher.__new__(SeasonalMatcher)
    matcher.device = device
    matcher.model = LoFTR(pretrained=None).to(device).eval()
    
    try:
        matcher.model.load_state_dict(torch.load(weights_path, map_location=device))
    except Exception as e:
        raise RuntimeError(f"Failed to load state_dict from '{weights_path}': {e}") from e
    return matcher


if __name__ == "__main__":
    # Entry point: initiate the pretrained matcher and cache its weights
    
    parser = argparse.ArgumentParser(description="Create and save the seasonal LoFTR matcher.")
    parser.add_argument("--out", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    matcher = SeasonalMatcher()
    matcher.save(args.out)
    print(f"Weights saved to {args.out}")