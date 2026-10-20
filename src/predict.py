"""Generate three-day predictions for test_inputs.npz."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.dataset import SSTDataset
from src.model import build_model, build_model_from_config
from src.train import choose_device

def load_checkpoint_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model_from_config(checkpoint["model_type"], checkpoint.get("model_config", {}),
                                    input_mean=float(checkpoint["input_mean"]), input_std=float(checkpoint["input_std"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint["model_type"], model.to(device).eval()


def run_model(model, loader, device):
    batches = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch   # files with targets (validation.npz) yield (x, y)
            batches.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(batches, axis=0)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--input", default="data/test_inputs.npz"); p.add_argument("--output", default="outputs/test_predictions.npz")
    p.add_argument("--model", default="persistence"); p.add_argument("--checkpoint", nargs="+", help="one checkpoint, or several to average"); 
    p.add_argument("--batch-size", type=int, default=64); p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]); args = p.parse_args()
    device = choose_device(args.device); dataset = SSTDataset(args.input, require_targets=False); loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    if args.checkpoint:
        families = {}                                                         # model_type -> list of prediction arrays
        for path in args.checkpoint:
            model_type, model = load_checkpoint_model(path, device)
            families.setdefault(model_type, []).append(run_model(model, loader, device))
            print(f"Loaded {model_type} from {path}")
        # average the seeds within each model type, then weight every model type equally
        predictions = np.mean([np.mean(runs, axis=0) for runs in families.values()], axis=0)
        model_type = " + ".join(f"{name} x{len(runs)}" for name, runs in families.items())
    else:
        model_type = args.model
        if model_type != "persistence": raise ValueError("A trained model requires --checkpoint")
        predictions = run_model(build_model(model_type).to(device).eval(), loader, device)

    with np.load(args.input, allow_pickle=False) as source:
        dates, lat, lon = source["dates"], source["lat"], source["lon"]
        mask = source["mask"] if "mask" in source else np.ones((len(lat), len(lon)), bool)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, predictions=predictions, dates=dates, lat=lat, lon=lon, mask=mask, model=np.asarray(model_type))
    print(f"Saved {predictions.shape[0]} forecasts from {model_type} to {output}")

if __name__ == "__main__": main()
