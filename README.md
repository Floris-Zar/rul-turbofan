# Turbofan engine Remaining Useful Life (RUL) prediction

Capstone project, Deep Learning course (semester 20261), Hanoi University of Science and Technology.

This project predicts how many operating cycles remain before a turbofan engine failure using the NASA C-MAPSS data set. It compares:

- `mlp` — MLP
- `cnn` — 1D-CNN
- `lstm` — LSTM
- `transformer` — Transformer encoder

## Repository structure

```text
├── app.py                  Gradio demo
├── Dockerfile              demo container
├── docker-compose.yml      Docker demo service
├── requirements.txt
├── checkpoints/            trained model checkpoints
├── data/CMAPSS/            NASA C-MAPSS FD001–FD004 data
└── src/
    ├── data.py             loading and preprocessing utilities
    ├── metrics.py          RMSE, MAE, and NASA PHM08 score
    ├── models.py           MLP, 1D-CNN, LSTM, Transformer
    └── train.py            training and evaluation entry point
```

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

Open `http://localhost:7860`. Select a C-MAPSS subset and test engine to compare available trained predictions across its operating cycles.

### Docker

```bash
docker compose up --build demo
```

## Method

Training targets are capped at 125 cycles. The preprocessing removes constant features, standardizes the remaining sensor and operating-setting inputs, and creates 30-cycle sliding windows. Test engines are left-padded when they contain fewer than 30 cycles. The demo evaluates a prediction at every observed cycle of the selected engine.