"""Training script for Experiment D: Multivariate LSTM on S-1 features [0, 6]."""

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
DATA_DIR = BASE_DIR / "data" / "processed" / "multivariate_d"
MODEL_DIR = BASE_DIR / "models" / "multivariate_d"
OUTPUT_DIR = BASE_DIR / "outputs" / "multivariate_d"

CHANNEL = "S-1"
INPUT_SIZE = 2
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 6
SEED = 42


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Random seed:", SEED)

    X_train = np.load(DATA_DIR / f"{CHANNEL}_X_train.npy")
    y_train = np.load(DATA_DIR / f"{CHANNEL}_y_train.npy")
    X_val = np.load(DATA_DIR / f"{CHANNEL}_X_val.npy")
    y_val = np.load(DATA_DIR / f"{CHANNEL}_y_val.npy")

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
        hidden_size=64,
        num_layers=1,
        output_size=1,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    patience_counter = 0
    train_history = []
    val_history = []
    checkpoint_path = MODEL_DIR / "multivariate_d_lstm_s1_best.pth"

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

    history_path = OUTPUT_DIR / "multivariate_d_training_history.npz"
    np.savez(
        history_path,
        train_loss=np.array(train_history),
        val_loss=np.array(val_history),
        best_val_loss=np.array(best_val_loss),
        seed=np.array(SEED),
    )

    loss_plot_path = OUTPUT_DIR / "multivariate_d_training_loss.png"
    plt.figure(figsize=(10, 5))
    plt.plot(train_history, label="Training Loss")
    plt.plot(val_history, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Multivariate LSTM (Features [0, 6]) Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()

    print("\n========== MULTIVARIATE D TRAINING COMPLETE ==========")
    print("Best validation loss:", f"{best_val_loss:.6f}")
    print("Epochs completed:", len(train_history))
    print("Random seed:", SEED)
    print("Best model:", checkpoint_path)
    print("Loss plot:", loss_plot_path)


if __name__ == "__main__":
    main()
