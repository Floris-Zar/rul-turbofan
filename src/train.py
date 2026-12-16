"""Train and evaluate one C-MAPSS RUL model."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .data import prepare_test_sequences, prepare_train_data
    from .metrics import evaluate
    from .models import MODEL_NAMES, build_model
except ImportError:
    from data import prepare_test_sequences, prepare_train_data
    from metrics import evaluate
    from models import MODEL_NAMES, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pad_or_crop_windows(windows: list[np.ndarray], window_size: int,
                       features: int) -> np.ndarray:
    """Pad short test histories on the left with zeros."""
    padded = np.zeros((len(windows), window_size, features), dtype=np.float32)
    for i, window in enumerate(windows):
        recent = window[-window_size:] if len(window) >= window_size else window
        padded[i, -len(recent):] = recent
    return padded


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = project_dir / "data" / "CMAPSS"

    x, y, scaler, features = prepare_train_data(
        data_dir,
        subset=args.subset,
        window_size=args.window_size,
        rul_clip=args.rul_clip,
    )
    if len(x) == 0:
        raise RuntimeError("No training sequences were generated")

    indices = np.arange(len(x))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(indices)
    split = int(len(indices) * (1.0 - args.validation_split))
    train_indices, val_indices = indices[:split], indices[split:] 

    x_train = torch.from_numpy(x[train_indices])
    y_train = torch.from_numpy(y[train_indices])
    x_val = torch.from_numpy(x[val_indices])
    y_val = torch.from_numpy(y[val_indices])

    train_loader = DataLoader(TensorDataset(x_train, y_train),
                              batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = build_model(args.model, input_features=len(features),
                        window_size=args.window_size, hidden_size=args.hidden_size).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_rmse = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            prediction = model(batch_x)
            loss = criterion(prediction, batch_y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_prediction = model(x_val.to(device)).cpu().numpy()
        val_prediction = np.maximum(val_prediction, 0.0)
        val_metrics = evaluate(y_val.numpy(), val_prediction)

        if val_metrics["RMSE"] < best_rmse:
            best_rmse = val_metrics["RMSE"]
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}

        if epoch == 1 or epoch % args.log_every == 0:
            print(f"Epoch {epoch:03d}/{args.epochs} - loss={np.mean(losses):.4f} "
                  f"- val_RMSE={val_metrics['RMSE']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    test_windows, true_rul = prepare_test_sequences(
        data_dir,
        subset=args.subset,
        scaler=scaler,
        feature_columns=features,
        window_size=args.window_size,
    )
    test_x = torch.from_numpy(pad_or_crop_windows(test_windows, args.window_size,
                                                   len(features)))

    model.eval()
    with torch.no_grad():
        test_prediction = model(test_x.to(device)).cpu().numpy()
    test_prediction = np.maximum(test_prediction, 0.0)
    test_metrics = evaluate(true_rul, test_prediction)

    checkpoint_dir = project_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{args.subset}_{args.model}.pt"
    torch.save({
        "model_name": args.model,
        "model_state": model.state_dict(),
        "window_size": args.window_size,
        "feature_columns": features,
        "subset": args.subset,
        "metrics": test_metrics,
    }, checkpoint_path)

    print("Test metrics:", json.dumps(test_metrics, indent=2))
    print("Checkpoint:", checkpoint_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a C-MAPSS RUL model")
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), default="lstm")
    parser.add_argument("--subset", choices=["FD001", "FD002", "FD003", "FD004"],
                        default="FD001")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--rul-clip", type=int, default=125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(train(parse_args()) or 0)