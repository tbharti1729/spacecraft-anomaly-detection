
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "data/raw/train"
OUTPUT_DIR = BASE_DIR / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "S-1"
WINDOW_SIZE = 100

# Load training telemetry
data = np.load(TRAIN_DIR / f"{CHANNEL}.npy").astype(np.float32)

print("Original shape:", data.shape)

# Initial experiment: Feature 0 only
data = data[:, 0:1]

# Chronological split
split_index = int(len(data) * 0.8)

train_data = data[:split_index]
val_data = data[split_index:]

# Fit scaler using training data only
mean = train_data.mean(axis=0)
std = train_data.std(axis=0)

# Prevent division by zero
std = np.where(std == 0, 1.0, std)

# Apply same scaling to both datasets
train_data = (train_data - mean) / std
val_data = (val_data - mean) / std

# Save normalization parameters
np.savez(
    OUTPUT_DIR / "S-1_scaler.npz",
    mean=mean,
    std=std
)

print("\nNormalization:")
print("Training mean:", mean)
print("Training std:", std)

print("\nTraining observations:", len(train_data))
print("Validation observations:", len(val_data))

# Create sliding windows
def create_sequences(data, window_size):

    X = []
    y = []

    for i in range(len(data) - window_size):

        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


X_train, y_train = create_sequences(
    train_data, WINDOW_SIZE
)

X_val, y_val = create_sequences(
    val_data, WINDOW_SIZE
)

print("\n--- SEQUENCE INFORMATION ---")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# Save prepared sequences
np.save(OUTPUT_DIR / "S-1_X_train.npy", X_train)
np.save(OUTPUT_DIR / "S-1_y_train.npy", y_train)

np.save(OUTPUT_DIR / "S-1_X_val.npy", X_val)
np.save(OUTPUT_DIR / "S-1_y_val.npy", y_val)

print("\nSequences saved successfully.")
