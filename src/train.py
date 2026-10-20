"""Train or evaluate one competition model from a YAML configuration."""
import argparse
import copy
import itertools
import json
import os
import random
from pathlib import Path
import mlflow
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from src.dataset import SSTDataset
from src.evaluate import rmse
from src.model import build_model, build_model_from_config

# Grid keys that belong in the config's `model:` section rather than at the top level.
# When you add a model parameter (e.g. nhead), add it here AND to build_model_from_config.
MODEL_KEYS = {"hidden_channels", "kernel_size", "dilations", "dropout", "nhead", "num_layers", "dim_feedforward"}


def flatten_dict(d, parent_key="", sep="."):
    items = {}

    for key, value in d.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key

        if isinstance(value, dict):
            items.update(flatten_dict(value, new_key, sep))
        else:
            items[new_key] = value

    return items


def next_grid_folder(base_output_dir):
    """Return the first unused folder: outputs/small_cnn_grid_1, _2, _3, ..."""
    number = 1
    while Path(f"{base_output_dir}_{number}").exists():
        number += 1
    return Path(f"{base_output_dir}_{number}")


def expand_grid(config):
    """Return (run_name, config) for every combination in the grid_search section."""
    grid = config.pop("grid_search")
    names = list(grid.keys())
    # Each grid search launch gets its own numbered folder, e.g. outputs/small_cnn_grid_2
    grid_dir = next_grid_folder(config.get(
        "output_dir", f"outputs/{config['model']['type']}"))
    trials = []
    # itertools.product gives every combination of the value lists
    for number, values in enumerate(itertools.product(*grid.values()), start=1):
        # fresh copy so trials never share settings
        trial_config = copy.deepcopy(config)
        for name, value in zip(names, values):
            if name in MODEL_KEYS:
                trial_config["model"][name] = value
            else:
                trial_config[name] = value

        trial_config["output_dir"] = str(
            grid_dir / f"trial_{number:02d}")  # own folder per trial
        # MLflow name, e.g. small_cnn_grid_2/trial7
        run_name = f"{grid_dir.name}/trial{number}"
        trials.append((run_name, trial_config))
    return trials


def choose_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA GPU is available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but MPS is not available")
    return torch.device(requested)


def evaluate(model, loader, mask, device, by_day=False):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            predictions.append(model(x.to(device)).cpu())
            targets.append(y)
    predictions, targets = torch.cat(predictions), torch.cat(targets)
    score = float(rmse(predictions, targets, mask))
    if not by_day:
        return score
    day_mse = ((predictions - targets) ** 2)[:, :, mask.bool()].mean(dim=(0, 2)) # the 3 values rmse() averages
    return score, [float(v) for v in day_mse.sqrt()]

def make_optimizer(config, params):
    name = config.get("optimizer", "adam").lower()
    lr, wd = float(config.get("learning_rate", 1e-3)), float(config.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {name}")

def make_scheduler(config, optimizer, epochs):
    name = config.get("scheduler", "none")
    if name == "none": return None
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(config.get("lr_factor", 0.5)), patience=int(config.get("lr_patience", 5)))
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=float(config.get("learning_rate", 1e-3)) * 0.01)
    raise ValueError(f"Unknown scheduler: {name}")

def run_training(config, run_name):
    seed = int(config.get("seed", 444))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model_cfg = config["model"]
    model_type = model_cfg["type"]
    batch_size = int(config.get("batch_size", 64))
    device = choose_device(config.get("device", "auto"))
    validation = SSTDataset(config["data"]["validation_file"])
    validation_loader = DataLoader(
        validation, batch_size=batch_size, shuffle=False)
    mask = torch.from_numpy(validation.mask)
    output_dir = Path(config.get("output_dir", f"outputs/{model_type}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "persistence":
        model = build_model("persistence").to(device)
        score = evaluate(model, validation_loader, mask, device)
        metrics = {"model": model_type, "validation_mean_rmse_c": score}
    else:
        training = SSTDataset(config["data"]["train_file"])
        if not np.array_equal(training.mask, validation.mask):
            raise ValueError("Training and validation masks do not match")
        mean, std = training.input_statistics()
        model = build_model_from_config(
            model_type, model_cfg, input_mean=mean, input_std=std, mask=training.mask).to(device)
        training_loader = DataLoader(
            training, batch_size=batch_size, shuffle=True, num_workers=int(config.get("num_workers", 0)))
        
        optimizer = make_optimizer(config, model.parameters())
        epochs = int(config.get("epochs", 10))
        scheduler = make_scheduler(config, optimizer, epochs)
        patience = config.get('early_stopping_patience')    # None = never stop early
        grad_clip = config.get('grad_clip')        # None = no clipping
        history = []
        best_score = float("inf")
        checkpoint_path = output_dir / "best_model.pt"
        best_epoch, best_day_scores = None, None
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(flatten_dict(config))
            mlflow.log_param("runtime_device", str(device))
            mask_device = mask.to(device)
            for epoch in range(1, epochs + 1):
                model.train()
                total_squared_error = torch.zeros((), device=device)  # stays on device: no CPU sync every batch
                total_values = 0
                for x, y in training_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    prediction = model(x)
                    error = (prediction[:, :, mask_device] -
                             y[:, :, mask_device]) ** 2
                    loss = error.mean()
                    loss.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    total_squared_error += error.detach().sum()
                    total_values += error.numel()
                train_rmse = (float(total_squared_error) / total_values) ** 0.5
                validation_score, day_scores = evaluate(
                    model, validation_loader, mask, device, by_day=True)
                current_lr = optimizer.param_groups[0]['lr']
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(validation_score)
                elif scheduler is not None:
                    scheduler.step()
                mlflow.log_metrics({
                    "training_rmse_c": train_rmse,
                    "validation_mean_rmse_c": validation_score,
                    **{f"validation_day{d}_rmse_c": s for d, s in enumerate(day_scores, start=1)},
                    "learning_rate": current_lr,
                }, step=epoch)
                history.append({"epoch": epoch, "training_rmse_c": train_rmse, "validation_mean_rmse_c": validation_score,
                                "validation_day_rmse_c": day_scores, "learning_rate": current_lr})
                print(f"Epoch {epoch:02d}: training RMSE {train_rmse:.4f} C; validation mean RMSE {validation_score:.4f} C "
                      f"(days {' / '.join(f'{s:.4f}' for s in day_scores)}); lr {current_lr:.1e}")
                if validation_score < best_score:
                    best_score, best_epoch, best_day_scores = validation_score, epoch, day_scores
                    torch.save({"model_type": model_type, "model_config": model_cfg, "input_mean": mean, "input_std": std,
                                "model_state_dict": model.state_dict(), "validation_mean_rmse_c": best_score,
                                "epoch": epoch}, checkpoint_path)
                elif patience is not None and epoch - best_epoch >= int(patience):
                    print(f"Early stopping at epoch {epoch}: no improvement since epoch {best_epoch}")
                    break
            mlflow.log_param("stopped_epoch", epoch)
            mlflow.log_metrics({f"best_validation_day{d}_rmse_c": s for d, s in enumerate(best_day_scores, start=1)})
            history_path = output_dir / "history.json"
            history_path.write_text(json.dumps(
                history, indent=2) + "\n", encoding="utf-8")
            score = best_score
            metrics = {"model": model_type, "device": str(device), "epochs": epochs, "input_mean_c": mean,
                       "input_std_c": std, "best_validation_mean_rmse_c": score, "checkpoint": str(checkpoint_path)}
            metrics_path = output_dir / "metrics.json"
            metrics_path.write_text(json.dumps(
                metrics, indent=2) + "\n", encoding="utf-8")
            mlflow.log_metric("best_validation_mean_rmse_c", best_score)
            mlflow.log_param("best_epoch", best_epoch)
            mlflow.log_artifact(str(checkpoint_path),
                                artifact_path="checkpoints")
            mlflow.log_artifact(str(history_path), artifact_path="results")
            mlflow.log_artifact(str(metrics_path), artifact_path="results")
            config_path = output_dir / "resolved_config.yaml"
            config_path.write_text(yaml.safe_dump(
                config, sort_keys=False), encoding="utf-8")
            mlflow.log_artifact(str(config_path), artifact_path="results")

    print(f"Validation mean RMSE: {score:.4f} C")
    print(f"Saved results to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    mlflow.set_tracking_uri(os.environ.get(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment("ocean-forecasting-competition")
    model_type = config["model"]["type"]

    if "grid_search" not in config:          # ordinary config: one run, same as before
        run_training(config, run_name=model_type)
        return
    if model_type == "persistence":
        raise ValueError(
            "grid_search does not apply to the persistence baseline")

    trials = expand_grid(config)
    print(f"Grid search: {len(trials)} trials")
    for number, (trial_name, trial_config) in enumerate(trials, start=1):
        print(f"\n=== Trial {number}/{len(trials)}: {trial_name} ===")
        # each trial = its own MLflow run
        run_training(trial_config, run_name=trial_name)

    print(
        f"\nAll trials completed. Check the MLflow UI at {mlflow.get_tracking_uri()}.")


if __name__ == "__main__":
    main()
