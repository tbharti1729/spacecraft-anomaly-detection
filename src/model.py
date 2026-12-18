
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):

    def __init__(
        self,
        input_size=1,
        hidden_size=64,
        num_layers=1,
        output_size=1
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        # LSTM processes the complete sequence
        output, (hidden, cell) = self.lstm(x)

        # Take the last time-step output
        last_output = output[:, -1, :]

        # Predict the next sensor reading
        prediction = self.fc(last_output)

        return prediction


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = LSTMForecaster().to(device)

    # Test input: batch of 64 sequences
    sample = torch.randn(64, 100, 1).to(device)

    prediction = model(sample)

    print("Device:", device)
    print("Input shape:", sample.shape)
    print("Output shape:", prediction.shape)

    print("\nModel architecture:")
    print(model)

    print(
        "\nTotal parameters:",
        sum(p.numel() for p in model.parameters())
    )

