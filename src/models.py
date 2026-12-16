"""Deep-learning architectures for turbofan RUL prediction."""

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_features: int, window_size: int = 30, hidden_size: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features * window_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    def __init__(self, input_features: int, window_size: int = 30, hidden_size: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(input_features, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        return self.head(self.encoder(x)).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, input_features: int, window_size: int = 30, hidden_size: int = 64,
                 num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_features, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=0.2 if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1]).squeeze(-1)


class Transformer(nn.Module):
    def __init__(self, input_features: int, window_size: int = 30, hidden_size: int = 64,
                 num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_projection = nn.Linear(input_features, hidden_size)
        self.position = nn.Parameter(torch.zeros(1, window_size, hidden_size))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        position = self.position[:, :length, :]
        if length > self.position.shape[1]:
            raise ValueError("Input sequence is longer than the configured window size")
        encoded = self.encoder(self.input_projection(x) + position)
        return self.head(encoded.mean(dim=1)).squeeze(-1)


MODEL_NAMES = {
    "mlp": "MLP",
    "cnn": "1D-CNN",
    "lstm": "LSTM",
    "transformer": "Transformer",
}

# Descriptive aliases useful to scripts and notebooks.
MLPModel = MLP
CNNModel = CNN1D
CNN = CNN1D
LSTMModel = LSTM
TransformerModel = Transformer


def build_model(name: str, input_features: int, window_size: int = 30,
                hidden_size: int = 64) -> nn.Module:
    """Instantiate a model by name: mlp, cnn, lstm, or transformer."""
    normalized = name.lower().replace("-", "_").replace(" ", "_")
    models = {
        "mlp": MLP,
        "cnn": CNN1D,
        "cnn1d": CNN1D,
        "lstm": LSTM,
        "transformer": Transformer,
    }
    if normalized not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from: mlp, cnn, lstm, transformer")
    return models[normalized](input_features=input_features, window_size=window_size,
                              hidden_size=hidden_size)