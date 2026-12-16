"""Evaluation metrics for remaining useful life prediction."""

import numpy as np


def rmse(y_true, y_pred) -> float:
    """Return root mean squared error."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


rmse_score = rmse


def mae(y_true, y_pred) -> float:
    """Return mean absolute error."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.mean(np.abs(y_true - y_pred)))


mae_score = mae


def nasa_score(y_true, y_pred) -> float:
    """Return the asymmetric NASA prognostics score."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    error = y_pred - y_true
    contributions = np.where(error < 0, np.exp(-error / 13.0) - 1.0,
                             np.exp(error / 10.0) - 1.0)
    return float(np.sum(contributions))


phm08_score = nasa_score
nasa_rul_score = nasa_score


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Return a small dictionary containing the main RUL metrics."""
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "NASA": nasa_score(y_true, y_pred),
    }
