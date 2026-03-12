"""
Violence Detection Video Classification
========================================
WARNING: Video loading may take several minutes depending on dataset size.
NOTE: This dataset has only ~11 videos — epochs reduced to 5 and batch size
      reduced to 2 to avoid overfitting on such a small dataset.

Dataset structure expected:
    violence_dataset/files/aggressive/     -> .mp4 files (label=1)
    violence_dataset/files/non_aggressive/ -> .mp4 files (label=0)
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
_BASE           = os.path.dirname(__file__)
DATASET_ROOT    = os.path.join(_BASE, "violence_dataset", "files")
AGGRESSIVE_DIR  = os.path.join(DATASET_ROOT, "aggressive")
NON_AGG_DIR     = os.path.join(DATASET_ROOT, "non_aggressive")
OUTPUTS_DIR     = os.path.join(_BASE, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

NUM_FRAMES      = 20          # evenly spaced frames to extract per video
FRAME_SIZE      = (112, 112)  # resize each frame to this resolution
NUM_EPOCHS      = 5           # reduced from 10 due to small dataset (~11 videos)
BATCH_SIZE      = 2           # reduced from 4 due to small dataset
VAL_SPLIT       = 0.1         # 10% of training data used for validation
RANDOM_STATE    = 42

CURVES_PATH     = os.path.join(OUTPUTS_DIR, "violence_training_curves.png")
PREDICTION_PATH = os.path.join(OUTPUTS_DIR, "violence_prediction_result.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — LOAD VIDEOS
# ══════════════════════════════════════════════════════════════════════════════
def extract_frames(video_path, num_frames=NUM_FRAMES, frame_size=FRAME_SIZE):
    """Open a video, extract `num_frames` evenly spaced frames, resize and
    normalise each to [0, 1].  Returns an ndarray of shape
    (num_frames, H, W, 3), or None if the video cannot be read."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        cap.release()
        return None

    # Pick evenly spaced frame indices across the whole video
    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            # Duplicate last good frame if read fails mid-video
            if frames:
                frames.append(frames[-1])
            else:
                frames.append(np.zeros((*frame_size, 3), dtype=np.float32))
            continue
        # OpenCV reads BGR — convert to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, frame_size)
        frame = frame.astype(np.float32) / 255.0   # normalise to [0, 1]
        frames.append(frame)

    cap.release()
    return np.array(frames)   # shape: (num_frames, H, W, 3)


def load_class(directory, label, X, y):
    """Load all .mp4 videos from `directory`, appending to X and y lists."""
    video_files = sorted([f for f in os.listdir(directory) if f.endswith(".mp4")])
    print(f"\nLoading {'aggressive' if label == 1 else 'non-aggressive'} videos "
          f"from: {directory}  ({len(video_files)} files)")

    for i, fname in enumerate(video_files):
        if i % 10 == 0:
            print(f"  Progress: {i}/{len(video_files)}")
        path = os.path.join(directory, fname)
        try:
            frames = extract_frames(path)
            if frames is None or len(frames) != NUM_FRAMES:
                print(f"  [SKIP] Could not extract frames from: {fname}")
                continue
            X.append(frames)
            y.append(label)
        except Exception as e:
            print(f"  [SKIP] Error reading {fname}: {e}")

    print(f"  Done — loaded {len([lbl for lbl in y if lbl == label])} videos.")


print("=" * 62)
print("SECTION 1 — LOADING VIDEOS")
print("=" * 62)
print("This may take several minutes…\n")

X, y = [], []
load_class(AGGRESSIVE_DIR,  label=1, X=X, y=y)
load_class(NON_AGG_DIR,     label=0, X=X, y=y)

# Convert to NumPy arrays
X = np.array(X, dtype=np.float32)  # shape: (N, 20, 112, 112, 3)
y = np.array(y, dtype=np.int32)    # shape: (N,)

print(f"\nFinal data array shape : {X.shape}")
print(f"Labels shape           : {y.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — EXPLORE DATA
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("SECTION 2 — DATA EXPLORATION")
print("=" * 62)

n_aggressive     = int(np.sum(y == 1))
n_non_aggressive = int(np.sum(y == 0))
print(f"Total videos          : {len(y)}")
print(f"  Aggressive (1)      : {n_aggressive}")
print(f"  Non-aggressive (0)  : {n_non_aggressive}")
print(f"Video array shape     : {X.shape}  (videos, frames, H, W, channels)")

# --- Display a strip of 5 frames from one aggressive and one non-aggressive ---
agg_idx = int(np.where(y == 1)[0][0])
non_idx = int(np.where(y == 0)[0][0])
sample_indices = np.linspace(0, NUM_FRAMES - 1, num=5, dtype=int)

fig, axes = plt.subplots(2, 5, figsize=(14, 6))
fig.suptitle("Sample Frames — Aggressive (top) vs Non-Aggressive (bottom)",
             fontsize=13, fontweight="bold")
labels_str = {1: "Aggressive", 0: "Non-Aggressive"}

for col, fi in enumerate(sample_indices):
    axes[0, col].imshow(X[agg_idx, fi])
    axes[0, col].set_title(f"Frame {fi}", fontsize=9)
    axes[0, col].axis("off")

    axes[1, col].imshow(X[non_idx, fi])
    axes[1, col].set_title(f"Frame {fi}", fontsize=9)
    axes[1, col].axis("off")

axes[0, 0].set_ylabel("Aggressive", fontsize=10, fontweight="bold")
axes[1, 0].set_ylabel("Non-Aggr.", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "violence_sample_frames.png"), dpi=120, bbox_inches="tight")
plt.close()
print("\nSample frame strip saved → violence_sample_frames.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — SPLIT DATA
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("SECTION 3 — TRAIN / TEST SPLIT  (80 / 20)")
print("=" * 62)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE
)

print(f"Training samples  : {len(y_train)}")
print(f"Test samples      : {len(y_test)}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — BUILD MODEL
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("SECTION 4 — BUILDING CNN-LSTM MODEL")
print("=" * 62)

input_shape = (NUM_FRAMES, *FRAME_SIZE, 3)  # (20, 112, 112, 3)

model = keras.Sequential([
    # --- Per-frame spatial feature extraction via TimeDistributed CNN ---
    layers.TimeDistributed(
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        input_shape=input_shape
    ),
    layers.TimeDistributed(layers.MaxPooling2D((2, 2))),

    layers.TimeDistributed(
        layers.Conv2D(64, (3, 3), activation="relu", padding="same")
    ),
    layers.TimeDistributed(layers.MaxPooling2D((2, 2))),

    layers.TimeDistributed(layers.Flatten()),

    # --- Temporal pattern learning across frames ---
    layers.LSTM(64),

    # --- Classifier head ---
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid"),   # binary output
], name="ViolenceDetector_CNN_LSTM")

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — TRAIN
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("SECTION 5 — TRAINING")
print("=" * 62)
print(f"Epochs: {NUM_EPOCHS}  |  Batch size: {BATCH_SIZE}  |  "
      f"Validation split: {int(VAL_SPLIT*100)}%")

history = model.fit(
    X_train, y_train,
    epochs=NUM_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VAL_SPLIT,
    verbose=1
)

# --- Plot and save training curves ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Violence Classifier — Training Curves", fontsize=13)

ax1.plot(history.history["accuracy"],     label="Train Acc")
ax1.plot(history.history["val_accuracy"], label="Val Acc")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True)

ax2.plot(history.history["loss"],     label="Train Loss")
ax2.plot(history.history["val_loss"], label="Val Loss")
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(CURVES_PATH, dpi=120, bbox_inches="tight")
plt.close()
print(f"\nTraining curves saved → {CURVES_PATH}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — EVALUATE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("SECTION 6 — EVALUATION ON TEST SET")
print("=" * 62)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_acc * 100:.2f}%")

# Get binary predictions (threshold = 0.5)
y_pred_prob = model.predict(X_test, verbose=0).flatten()
y_pred      = (y_pred_prob >= 0.5).astype(int)

precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)

print(f"\nPrecision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nFull Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Non-Aggressive", "Aggressive"],
    zero_division=0
))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — PREDICT ON A SINGLE VIDEO
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("SECTION 7 — SINGLE VIDEO PREDICTION")
print("=" * 62)

# Use the first aggressive video as the sample
sample_video_path = os.path.join(AGGRESSIVE_DIR, "0.mp4")
true_label        = "Aggressive"

print(f"Sample video : {sample_video_path}  (true label: {true_label})")

# Extract frames the same way as during loading
sample_frames = extract_frames(sample_video_path)
if sample_frames is None:
    print("ERROR: Could not load sample video.")
else:
    sample_input = np.expand_dims(sample_frames, axis=0)  # shape: (1, 20, 112, 112, 3)
    confidence   = float(model.predict(sample_input, verbose=0)[0][0])
    predicted    = "Aggressive" if confidence >= 0.5 else "Non-Aggressive"
    display_conf = confidence if confidence >= 0.5 else 1.0 - confidence

    print(f"\nPredicted : {predicted}")
    print(f"Confidence: {display_conf * 100:.2f}%")
    print(f"True Label: {true_label}")

    # --- Display a strip of 5 evenly spaced frames from the sample video ---
    strip_indices = np.linspace(0, NUM_FRAMES - 1, num=5, dtype=int)
    fig, axes = plt.subplots(1, 5, figsize=(14, 3))
    fig.suptitle(
        f"Sample Prediction — Predicted: {predicted}  "
        f"({display_conf * 100:.1f}% confidence)\nTrue: {true_label}",
        fontsize=12
    )
    for col, fi in enumerate(strip_indices):
        axes[col].imshow(sample_frames[fi])
        axes[col].set_title(f"Frame {fi}", fontsize=9)
        axes[col].axis("off")

    plt.tight_layout()
    plt.savefig(PREDICTION_PATH, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nPrediction image saved → {PREDICTION_PATH}")

print("\n[Done]")
