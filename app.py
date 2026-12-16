"""Gradio demo for comparing C-MAPSS RUL model predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import gradio as gr
except ImportError:
    gr = None

from src.data import (fit_scaler, get_feature_columns, load_data, scale_dataframe)
from src.models import MODEL_NAMES, build_model


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "CMAPSS"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"


def available_checkpoints(subset: str) -> list[str]:
    if not CHECKPOINT_DIR.exists():
        return []
    return [path.stem.rsplit("_", 1)[-1]
            for path in sorted(CHECKPOINT_DIR.glob(f"{subset}_*.pt"))]


def predict_engine(subset: str, engine: int) -> pd.DataFrame:
    test = load_data(DATA_DIR / f"test_{subset}.txt")
    train = load_data(DATA_DIR / f"train_{subset}.txt")
    features = get_feature_columns(train)
    scaler = fit_scaler(train, features)
    test = scale_dataframe(test, scaler, features)

    engine_data = test[test["unit"] == engine].copy()
    if engine_data.empty:
        return pd.DataFrame(columns=["cycle", "RUL"])

    values = engine_data[features].to_numpy(dtype=np.float32)
    device = torch.device("cpu")
    rows = []

    for model_key in available_checkpoints(subset):
        checkpoint = torch.load(CHECKPOINT_DIR / f"{subset}_{model_key}.pt",
                                map_location=device, weights_only=True)
        window_size = int(checkpoint["window_size"])
        model = build_model(model_key, len(features), window_size)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        predictions = []
        for end in range(len(values)):
            recent = values[max(0, end - window_size + 1):end + 1]
            window = np.zeros((window_size, len(features)), dtype=np.float32)
            window[-len(recent):] = recent
            with torch.no_grad():
                prediction = model(torch.from_numpy(window).unsqueeze(0)).item()
            predictions.append(max(0.0, float(prediction)))
        rows.append((MODEL_NAMES[model_key], predictions))

    result = pd.DataFrame({"cycle": engine_data["cycle"].to_numpy()})
    for display_name, predictions in rows:
        result[display_name] = predictions
    return result


def engine_choices(subset: str) -> list[int]:
    test = load_data(DATA_DIR / f"test_{subset}.txt")
    return sorted(test["unit"].unique().tolist())


def launch() -> None:
    if gr is None:
        raise RuntimeError("Gradio is not installed. Run: pip install gradio")

    with gr.Blocks(title="C-MAPSS RUL Demo") as demo:
        gr.Markdown("# Turbofan Remaining Useful Life\nCompare trained MLP, 1D-CNN, LSTM, and Transformer predictions.")
        with gr.Row():
            subset = gr.Dropdown(["FD001", "FD002", "FD003", "FD004"], value="FD001", label="Dataset")
            engine = gr.Dropdown(engine_choices("FD001"), value=1, label="Engine")
        plot = gr.LinePlot(x="cycle", y=None, title="Predicted RUL by cycle")

        def update_engine(subset_name: str):
            choices = engine_choices(subset_name)
            return gr.update(choices=choices, value=choices[0] if choices else None)

        def update_plot(subset_name: str, engine_id: int):
            frame = predict_engine(subset_name, engine_id)
            if frame.empty:
                return gr.update(value=None)
            long_frame = frame.melt(id_vars="cycle", var_name="model", value_name="RUL")
            return gr.update(value=long_frame, x="cycle", y="RUL", color="model")

        subset.change(update_engine, subset, engine)
        engine.change(update_plot, [subset, engine], plot)

    demo.launch()


if __name__ == "__main__":
    launch()
