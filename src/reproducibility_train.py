"""Reproducibility study: training for Experiment A vs Experiment D across seeds.

Usage:
    python reproducibility_train.py --experiment exp_a --seed 21

Architecture, optimizer, schedule and data are identical to the original
Experiment A / Experiment D training scripts; only the random seed varies.
Every run writes to its own directory and never touches the original models
or outputs.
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

from multivariate_model import MultivariateLSTMForecaster
from multivariate_d_model import MultivariateDLSTMForecaster


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = BASE_DIR / "data" / "processed" / "reproducibility"
MODEL_ROOT = BASE_DIR / "models" / "reproducibility"
OUTPUT_ROOT = BASE_DIR / "outputs" / "reproducibility" / "runs"

CHANNEL = "S-1"
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 6

EXPERIMENTS = {
    "exp_a": {
        "label": "Experiment A (multivariate 3-feature)",
        "features": [0, 5, 6],
        "model_class": MultivariateLSTMForecaster,
        "checkpoint_name": "multivariate_a_lstm_s1_best.pth",
    },
    "exp_d": {
        "label": "Experiment D (multivariate 2-feature)",
        "features": [0, 6],
        "model_class": MultivariateDLSTMForecaster,
        "checkpoint_name": "multivariate_d_lstm_s1_best.pth",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--seed", required=True, type=int)
    return parser.parse_args()


def run_dir(experiment, seed):
    return OUTPUT_ROOT / f"{experiment}_seed{seed}"


def model_dir(experiment, seed):
    return MODEL_ROOT / f"{experiment}_seed{seed}"


def main():
    args = parse_args()
    spec = EXPERIMENTS[args.experiment]
    experiment, seed = args.experiment, args.seed

    m_dir = model_dir(experiment, seed)
    r_dir = run_dir(experiment, seed)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"========== REPRODUCIBILITY TRAIN | {spec['label']} | SEED {seed} ==========")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Random seed:", seed)

    data_dir = DATA_ROOT / experiment
    X_train = np.load(data_dir / f"{CHANNEL}_X_train.npy")
    y_train = np.load(data_dir / f"{CHANNEL}_y_train.npy")
    X_val = np.load(data_dir / f"{CHANNEL}_X_val.npy")
    y_val = np.load(data_dir / f"{CHANNEL}_y_val.npy")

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

    model = spec["model_class"](
        input_size=len(spec["features"]),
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
    checkpoint_path = m_dir / spec["checkpoint_name"]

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
    )

    loss_plot_path = r_dir / "training_loss.png"
    plt.figure(figsize=(10, 5))
    plt.plot(train_history, label="Training Loss")
    plt.plot(val_history, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(f"{spec['label']} (seed {seed}): Training vs Validation Loss")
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
