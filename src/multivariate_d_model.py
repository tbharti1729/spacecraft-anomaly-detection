"""Multivariate PyTorch LSTM forecaster for Experiment D: NASA SMAP S-1, features [0, 6]."""

import torch
import torch.nn as nn


class MultivariateDLSTMForecaster(nn.Module):
    """LSTM forecaster predicting next-step Feature 0 from 2-feature telemetry."""

    def __init__(
        self,
        input_size=2,
        hidden_size=64,
        num_layers=1,
        output_size=1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """Forward pass over (batch, seq_len, input_size) -> (batch, output_size)."""
        output, _ = self.lstm(x)
        last_output = output[:, -1, :]
        return self.fc(last_output)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultivariateDLSTMForecaster().to(device)
    sample = torch.randn(64, 100, 2).to(device)
    prediction = model(sample)
    print("Device:", device)
    print("Input shape:", sample.shape)
    print("Output shape:", prediction.shape)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
