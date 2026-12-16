# Turbofan engine Remaining Useful Life (RUL) prediction

Capstone project, Deep Learning course (semester 20261), Hanoi University of Science and Technology.

This project predicts how many operating cycles remain before a turbofan engine failure using the NASA C-MAPSS data set. It compares:

- `mlp` — MLP
- `cnn` — 1D-CNN
- `lstm` — LSTM
- `transformer` — Transformer encoder

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train a model

```bash
python src/train.py --model lstm --subset FD001 --epochs 20
python src/train.py --model cnn --subset FD001 --epochs 20
python src/train.py --model mlp --subset FD001 --epochs 20
python src/train.py --model transformer --subset FD001 --epochs 20
```

Checkpoints are written to `checkpoints/`. The command reports RMSE, MAE, and the asymmetric NASA PHM08 score on the test set.

Run `python src/train.py --help` for all options.

## Gradio demo

After training at least one model:

```bash
python app.py
```

Select a C-MAPSS subset and test engine to compare the available trained predictions across its operating cycles.