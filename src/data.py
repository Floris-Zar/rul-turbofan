"""Loading and preprocessing utilities for the NASA C-MAPSS dataset."""

from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


COLUMN_NAMES = [
    "unit", "cycle", "setting_1", "setting_2", "setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a C-MAPSS text file and add conventional column names."""
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Expected 26 columns in {path}, but found {frame.shape[1]}"
        )
    frame.columns = COLUMN_NAMES
    return frame


load_cmapss = load_data


def add_rul(df: pd.DataFrame, clip: Optional[int] = None) -> pd.DataFrame:
    """Append the remaining useful life for each row in a training frame."""
    result = df.copy()
    max_cycles = result.groupby("unit", sort=False)["cycle"].transform("max")
    result["RUL"] = max_cycles - result["cycle"]
    if clip is not None:
        result["RUL"] = result["RUL"].clip(upper=clip)
    return result


add_remaining_useful_life = add_rul


def get_feature_columns(df: pd.DataFrame, exclude_constant: bool = True) -> list[str]:
    """Return settings and sensor columns, optionally removing constants."""
    columns = [f"setting_{i}" for i in range(1, 4)] + [
        f"sensor_{i}" for i in range(1, 22)
    ]
    if exclude_constant:
        columns = [c for c in columns if df[c].nunique(dropna=False) > 1]
    return columns


def fit_scaler(train_df: pd.DataFrame, feature_columns: Iterable[str]) -> StandardScaler:
    """Fit a standard scaler on training observations only."""
    feature_columns = list(feature_columns)
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns].to_numpy(dtype=np.float32))
    return scaler


def scale_dataframe(
    df: pd.DataFrame,
    scaler: StandardScaler,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    """Scale selected feature columns without modifying any identifying columns."""
    result = df.copy()
    feature_columns = list(feature_columns)
    result[feature_columns] = scaler.transform(result[feature_columns].to_numpy(dtype=np.float32))
    return result


def create_sequences(
    df: pd.DataFrame,
    feature_columns: Iterable[str],
    window_size: int = 30,
    rul_column: str = "RUL",
) -> Tuple[np.ndarray, np.ndarray]:
    """Create one window/target pair for every valid engine cycle."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1")

    feature_columns = list(feature_columns)
    x_windows: list[np.ndarray] = []
    y_targets: list[float] = []

    for _, engine in df.groupby("unit", sort=False):
        values = engine[feature_columns].to_numpy(dtype=np.float32)
        targets = engine[rul_column].to_numpy(dtype=np.float32)
        for end in range(window_size - 1, len(engine)):
            x_windows.append(values[end - window_size + 1:end + 1])
            y_targets.append(targets[end])

    if not x_windows:
        return (
            np.empty((0, window_size, len(feature_columns)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.asarray(x_windows, dtype=np.float32), np.asarray(y_targets, dtype=np.float32)


prepare_sequences = create_sequences


def prepare_train_data(
    data_dir: str | Path,
    subset: str = "FD001",
    window_size: int = 30,
    rul_clip: Optional[int] = 125,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, list[str]]:
    """Load and preprocess a C-MAPSS training split."""
    data_dir = Path(data_dir)
    train = load_data(data_dir / f"train_{subset}.txt")
    train = add_rul(train, clip=rul_clip)
    features = get_feature_columns(train)
    scaler = fit_scaler(train, features)
    train = scale_dataframe(train, scaler, features)
    x, y = create_sequences(train, features, window_size=window_size)
    return x, y, scaler, features


def prepare_test_sequences(
    data_dir: str | Path,
    subset: str,
    scaler: StandardScaler,
    feature_columns: Iterable[str],
    window_size: int = 30,
) -> Tuple[list[np.ndarray], np.ndarray]:
    """Prepare test engine histories and the true RUL values."""
    data_dir = Path(data_dir)
    test = load_data(data_dir / f"test_{subset}.txt")
    test = scale_dataframe(test, scaler, feature_columns)

    engines: list[np.ndarray] = []
    for _, engine in test.groupby("unit", sort=False):
        values = engine[list(feature_columns)].to_numpy(dtype=np.float32)
        engines.append(values[-window_size:] if len(values) >= window_size else values)

    rul_path = data_dir / f"RUL_{subset}.txt"
    true_rul = np.loadtxt(rul_path, dtype=np.float32).reshape(-1)
    if len(true_rul) != len(engines):
        raise ValueError(
            f"RUL file has {len(true_rul)} values but test split has {len(engines)} engines"
        )
    return engines, true_rul

