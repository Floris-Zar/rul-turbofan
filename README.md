# Turbofan engine Remaining Useful Life (RUL) prediction

Capstone project, Deep Learning course (semester 20261), Hanoi University of Science and Technology.

This project predicts how many operating cycles remain before a turbofan engine failure using the NASA C-MAPSS data set. It compares:

- `mlp` — MLP
- `cnn` — 1D-CNN
- `lstm` — LSTM
- `transformer` — Transformer encoder

## Results

Every model was trained on every subset with 3 seeds (48 runs, `src/run_all.py`), then summarised by `src/summarize.py`. Mean ± standard deviation over 3 seeds (0, 1, 2); lower is better, best value per subset in bold.

**Test RMSE (cycles) against the true RUL given by NASA**

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| MLP | 16.02 ± 0.49 | 27.67 ± 0.76 | **14.58 ± 0.50** | 27.53 ± 0.74 |
| 1D-CNN | 20.62 ± 1.94 | 31.66 ± 0.75 | 23.18 ± 1.13 | 32.60 ± 1.16 |
| LSTM | **15.68 ± 0.44** | **27.07 ± 0.68** | 16.38 ± 1.14 | **26.59 ± 0.20** |
| Transformer | 17.52 ± 0.29 | 27.30 ± 1.19 | 17.25 ± 0.43 | 27.17 ± 0.71 |

**Test RMSE (cycles) against the true RUL capped at 125 cycles** (the training target)

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| MLP | 14.76 ± 0.47 | 14.44 ± 0.72 | **13.21 ± 0.68** | 15.24 ± 0.30 |
| 1D-CNN | 19.60 ± 2.09 | 19.15 ± 0.52 | 22.21 ± 1.38 | 22.45 ± 1.05 |
| LSTM | **14.59 ± 0.30** | **14.24 ± 0.26** | 15.27 ± 1.47 | **14.84 ± 0.31** |
| Transformer | 16.38 ± 0.29 | 15.37 ± 0.60 | 16.54 ± 0.51 | 15.66 ± 0.42 |

**Test MAE (cycles)**

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| MLP | 12.23 ± 0.46 | 18.19 ± 0.54 | **11.18 ± 0.27** | 19.88 ± 0.53 |
| 1D-CNN | 16.03 ± 1.51 | 22.29 ± 0.19 | 18.33 ± 0.69 | 24.84 ± 0.57 |
| LSTM | **11.87 ± 0.30** | **17.99 ± 0.37** | 12.02 ± 0.90 | **19.15 ± 0.19** |
| Transformer | 13.21 ± 0.13 | 18.38 ± 0.58 | 13.10 ± 0.12 | 19.71 ± 0.21 |

**NASA PHM08 score** (asymmetric, late predictions cost more)

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| MLP | 474 ± 42 | **9404 ± 1565** | **491 ± 124** | 5519 ± 812 |
| 1D-CNN | 1507 ± 1241 | 20307 ± 1489 | 2563 ± 1268 | 17589 ± 9053 |
| LSTM | **431 ± 43** | 9417 ± 676 | 772 ± 310 | 5635 ± 1185 |
| Transformer | 602 ± 127 | 10444 ± 3756 | 787 ± 233 | **5208 ± 863** |

On FD002 and FD004, 22 % and 27 % of the test engines still have more than 125 cycles left (11 % and 15 % on FD001 and FD003). The models are trained on the RUL capped at 125 and almost never predict above it, which explains most of the gap between the first two tables.

- The **LSTM** has the lowest RMSE on FD001, FD002 and FD004.
- The **MLP** on the flattened 30-cycle window is a strong baseline: best on FD003, within 0.4 cycle of the LSTM on FD001, and by far the fastest to train (9 s per run on average).
- The **Transformer** comes close to the LSTM on the multi-condition subsets (FD002, FD004), where it has the best NASA score on FD004, but is behind on FD001 and FD003 and is the slowest to train (about 4 min per run on CPU).
- The **1D-CNN** is clearly the weakest and the least stable from one seed to another: its validation error stops improving after a few epochs (see `results/figures/learning_curves_FD001.png`).

![RMSE by subset](results/figures/rmse_by_subset.png)

![Predictions on FD001](results/figures/test_predictions_FD001.png)

![Test errors](results/figures/error_distribution.png)

All the figures are in `results/figures/`, every run is in `results/all_runs.csv` and the mean ± std in `results/summary.csv`.

## Repository structure

```text
├── app.py                  Gradio demo
├── Dockerfile              demo container
├── docker-compose.yml      Docker demo service
├── requirements.txt
├── checkpoints/            trained demo models (one per subset and model)
├── results/                tables of the 48 runs, summary and figures
├── data/CMAPSS/            NASA C-MAPSS FD001–FD004 data
└── src/
    ├── data.py             loading and preprocessing utilities
    ├── metrics.py          RMSE, MAE, and NASA PHM08 score
    ├── models.py           MLP, 1D-CNN, LSTM, Transformer
    ├── train.py            training and evaluation entry point
    ├── run_all.py          full experiment (4 models × 4 subsets × 3 seeds)
    └── summarize.py        tables, figures and selection of the demo models
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train a model

```bash
python src/train.py --model lstm --subset FD001
python src/train.py --model cnn --subset FD001
python src/train.py --model mlp --subset FD001
python src/train.py --model transformer --subset FD001
```

Checkpoints are written to `checkpoints/`, with the fitted preprocessing, so the demo applies exactly the same normalisation. The command reports RMSE, MAE and the asymmetric NASA PHM08 score on the test set, and the RMSE against the true RUL capped at 125.

Run `python src/train.py --help` for all options.

## Full experiment

```bash
python src/run_all.py        # 48 runs, about 1 h 20 on 2 CPU cores
python src/summarize.py      # tables, figures and demo models
```

`run_all.py` appends every finished run to `results/runs.jsonl` and skips the runs already there, so it can be stopped and restarted. `--models`, `--subsets` and `--seeds` select a part of the experiment. `summarize.py` keeps, for each subset and model, the seed with the lowest **validation** RMSE as the demo model (`checkpoints/<subset>_<model>.pt`), so the test set is never used for model selection.

## Gradio demo

The trained demo models are in `checkpoints/`, so the demo runs without training:

```bash
python app.py
```

Open `http://localhost:7860`. Select a C-MAPSS subset and test engine to compare available trained predictions across its operating cycles.

### Docker

```bash
docker compose up --build demo
```

## Method

**Preprocessing** (`src/data.py`)

- 14 informative sensors are kept (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21); the other 7 are constant or flat.
- Operating conditions are found with K-Means on the 3 settings (6 for FD002 and FD004, 1 otherwise). Each sensor is z-score normalised **per operating condition**, and the condition is added as a one-hot input (20 features instead of 14).
- Training targets are the RUL capped at 125 cycles.
- 30-cycle sliding windows; test engines shorter than 30 cycles are left-padded by repeating their first cycle.
- 20 % of the training **engines** (not windows) are held out for validation, so overlapping windows of one engine never appear in both sets. Normalisation statistics come from the training engines only.

**Training** (`src/train.py`)

- MSE loss on RUL / 125, so every model trains on targets in [0, 1].
- Adam (learning rate 1e-3, weight decay 1e-4), batch size 256, gradient clipping at norm 1.
- The learning rate is halved when the validation RMSE stops improving for 4 epochs.
- Early stopping after 12 epochs without improvement (at most 60 epochs); the best validation checkpoint is kept.

The demo evaluates a prediction at every observed cycle of the selected engine.
