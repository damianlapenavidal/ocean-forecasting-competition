"""Score a predictions .npz against a file with targets, using the official masked RMSE."""
import argparse
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--targets", default="data/validation.npz")
    args = p.parse_args()
    with np.load(args.predictions, allow_pickle=False) as data:
        predictions, model = data["predictions"], str(data["model"])
    with np.load(args.targets, allow_pickle=False) as data:
        y, mask = data["y"], data["mask"]
    if predictions.shape != y.shape: raise ValueError(f"Shape mismatch: {predictions.shape} vs {y.shape}")
    day_rmse = np.sqrt(((predictions - y) ** 2)[:, :, mask].mean(axis=(0, 2)))   # same as src/evaluate.py
    print(f"{model}: mean RMSE {day_rmse.mean():.4f} C (days {' / '.join(f'{v:.4f}' for v in day_rmse)})")


if __name__ == "__main__": main()
