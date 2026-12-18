
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from model import LSTMForecaster


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 6

torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. LOAD DATA
# ==========================================

X_train = np.load(DATA_DIR / "S-1_X_train.npy")
y_train = np.load(DATA_DIR / "S-1_y_train.npy")

X_val = np.load(DATA_DIR / "S-1_X_val.npy")
y_val = np.load(DATA_DIR / "S-1_y_val.npy")

print("\nTraining data:", X_train.shape)
print("Training targets:", y_train.shape)

print("Validation data:", X_val.shape)
print("Validation targets:", y_val.shape)


# ==========================================
# 3. CONVERT TO PYTORCH TENSORS
# ==========================================

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# 4. INITIALIZE MODEL
# ==========================================

model = LSTMForecaster(
    input_size=1,
    hidden_size=64,
    num_layers=1,
    output_size=1
).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nModel initialized successfully.")


# ==========================================
# 5. TRAINING LOOP
# ==========================================

best_val_loss = float("inf")
patience_counter = 0

train_history = []
val_history = []

for epoch in range(EPOCHS):

    # -------- TRAINING --------

    model.train()
    train_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(X_batch)

        loss = criterion(predictions, y_batch)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        train_loss += loss.item() * X_batch.size(0)

    train_loss /= len(train_dataset)


    # -------- VALIDATION --------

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


    # -------- CHECKPOINTING --------

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        patience_counter = 0

        torch.save(
            model.state_dict(),
            MODEL_DIR / "lstm_s1_best.pth"
        )

        status = "Best model saved"

    else:

        patience_counter += 1
        status = f"Patience: {patience_counter}/{PATIENCE}"


    print(
        f"Epoch [{epoch+1:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"{status}"
    )

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ==========================================
# 6. SAVE TRAINING HISTORY
# ==========================================

np.savez(
    OUTPUT_DIR / "training_history.npz",
    train_loss=np.array(train_history),
    val_loss=np.array(val_history)
)


# ==========================================
# 7. PLOT LOSS CURVES
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(train_history, label="Training Loss")
plt.plot(val_history, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("LSTM Training and Validation Loss")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "lstm_training_loss.png",
    dpi=150
)

plt.show()


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n========== TRAINING COMPLETE ==========")

print("Best validation loss:", best_val_loss)
print("Epochs completed:", len(train_history))

print(
    "Best model:",
    MODEL_DIR / "lstm_s1_best.pth"
)

print(
    "Loss plot:",
    OUTPUT_DIR / "lstm_training_loss.png"
)
