"""Cross-channel evaluation: training for one (channel, seed).

Replicates the verified Experiment D training procedure exactly - same model
class (multivariate_d_model.MultivariateDLSTMForecaster), Adam(1e-3), MSE loss,
max 30 epochs, patience 6, batch size 64, gradient clipping at 1.0 - with only
the channel and the random seed varying.

Usage:
    python cross_channel_train.py --channel P-1 --seed 21
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from multivariate_d_model import MultivariateDLSTMForecaster


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = BASE_DIR / "data" / "processed" / "cross_channel"
MODEL_ROOT = BASE_DIR / "models" / "cross_channel"
OUTPUT_ROOT = BASE_DIR / "outputs" / "cross_channel" / "runs"

INPUT_SIZE = 2
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 6
HIDDEN_SIZE = 64
NUM_LAYERS = 1
OUTPUT_SIZE = 1
EXPECTED_PARAMETERS = 17473  # verified for the Experiment D architecture


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--seed", required=True, type=int)
    return parser.parse_args()


def run_dir(channel, seed):
    return OUTPUT_ROOT / f"{channel}_seed{seed}"


def model_dir(channel, seed):
    return MODEL_ROOT / f"{channel}_seed{seed}"


def main():
    args = parse_args()
    channel, seed = args.channel, args.seed

    m_dir = model_dir(channel, seed)
    r_dir = run_dir(channel, seed)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"========== CROSS-CHANNEL TRAIN | {channel} | SEED {seed} ==========")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Random seed:", seed)

    data_dir = DATA_ROOT / channel
    X_train = np.load(data_dir / f"{channel}_X_train.npy")
    y_train = np.load(data_dir / f"{channel}_y_train.npy")
    X_val = np.load(data_dir / f"{channel}_X_val.npy")
    y_val = np.load(data_dir / f"{channel}_y_val.npy")

    print("Training data:", X_train.shape, "Targets:", y_train.shape)
    print("Validation data:", X_val.shape, "Targets:", y_val.shape)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MultivariateDLSTMForecaster(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=OUTPUT_SIZE,
    ).to(device)

    parameter_count = sum(p.numel() for p in model.parameters())
    print("Model architecture:", model)
    print("Total parameters:", parameter_count)
    if parameter_count != EXPECTED_PARAMETERS:
        raise AssertionError(
            f"Architecture mismatch: expected {EXPECTED_PARAMETERS} parameters "
            f"(Experiment D reference), got {parameter_count}"
        )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    patience_counter = 0
    train_history = []
    val_history = []
    checkpoint_path = m_dir / f"cross_channel_{channel}_seed{seed}_best.pth"

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)
        train_loss /= len(train_dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        val_loss /= len(val_dataset)

        train_history.append(train_loss)
        val_history.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            status = "Best model saved"
        else:
            patience_counter += 1
            status = f"Patience: {patience_counter}/{PATIENCE}"

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"{status}"
        )

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    np.savez(
        r_dir / "training_history.npz",
        train_loss=np.array(train_history),
        val_loss=np.array(val_history),
        best_val_loss=np.array(best_val_loss),
        seed=np.array(seed),
        epochs_run=np.array(len(train_history)),
        parameters=np.array(parameter_count),
    )

    loss_plot_path = r_dir / "training_loss.png"
    plt.figure(figsize=(10, 5))
    plt.plot(train_history, label="Training Loss")
    plt.plot(val_history, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(f"Cross-Channel LSTM ({channel}, features [0, 6], seed {seed}): Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()

    print("\n========== TRAINING COMPLETE ==========")
    print("Best validation loss:", f"{best_val_loss:.6f}")
    print("Epochs completed:", len(train_history))
    print("Random seed:", seed)
    print("Best model:", checkpoint_path)
    print("Loss plot:", loss_plot_path)


if __name__ == "__main__":
    main()
