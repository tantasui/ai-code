"""
Flower Image Classification using TensorFlow / Keras
Dataset: Oxford 17 Flowers (pre-split into train/ and validation/ directories)
"""

# ============================================================
# SECTION 1 — SETUP & IMPORTS
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# ── Constants ──────────────────────────────────────────────
IMAGE_SIZE  = (180, 180)   # resize every image to this spatial dimension
BATCH_SIZE  = 32           # images per training step
EPOCHS      = 15           # full passes over the training data
AUTOTUNE    = tf.data.AUTOTUNE

# ── Dataset paths ──────────────────────────────────────────
BASE_DIR    = os.path.join(os.path.dirname(__file__), "flowers")
TRAIN_DIR   = os.path.join(BASE_DIR, "train")
VAL_DIR     = os.path.join(BASE_DIR, "validation")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Single sample image used in the prediction demo (Section 9)
SAMPLE_IMAGE_PATH = os.path.join(VAL_DIR, "daisy", "image_0801.jpg")


# ============================================================
# SECTION 2 — LOAD DATA
# ============================================================

print("\n" + "="*60)
print("SECTION 2 — LOADING DATA")
print("="*60)

# Load training split — no automatic validation split (shuffle=True for training)
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42,
    label_mode="int",          # integer labels → sparse_categorical_crossentropy
)

# Load validation split — no shuffling needed for evaluation
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    seed=42,
    label_mode="int",
)

# Derive class metadata from the training dataset
class_names = train_ds.class_names
num_classes = len(class_names)


# ============================================================
# SECTION 3 — EXPLORE DATA
# ============================================================

print("\n" + "="*60)
print("SECTION 3 — DATA EXPLORATION")
print("="*60)

print(f"Number of classes : {num_classes}")
print(f"Class names       : {class_names}")

# ── Display a 3×3 grid of sample images ───────────────────
# Grab one batch from the training set
images_batch, labels_batch = next(iter(train_ds))

plt.figure(figsize=(10, 10))
for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    # Images are still in [0, 255] uint8 / float32 — cast for display
    img = images_batch[i].numpy().astype("uint8")
    label_idx = labels_batch[i].numpy()
    plt.imshow(img)
    plt.title(class_names[label_idx], fontsize=11)
    plt.axis("off")

plt.suptitle("Sample Training Images", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "sample_images.png"), bbox_inches="tight")
plt.show()
print("Saved sample image grid → sample_images.png")


# ============================================================
# SECTION 4 — PREPROCESS (cache + prefetch for performance)
# ============================================================

print("\n" + "="*60)
print("SECTION 4 — PREPROCESSING & PERFORMANCE TUNING")
print("="*60)

# Cache dataset in memory after first load; prefetch overlaps data I/O with training.
# NOTE: pixel normalisation and augmentation live inside the model (see Section 5),
#       so the raw [0, 255] tensors are cached here — avoids re-augmenting cached data.
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

print("Applied .cache() and .prefetch() to both datasets.")


# ============================================================
# SECTION 5 — BUILD MODEL
# ============================================================

print("\n" + "="*60)
print("SECTION 5 — BUILDING MODEL")
print("="*60)

# ── Data augmentation sub-model (training only) ───────────
# When training=False (inference), these layers are a no-op.
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),    # randomly mirror images left–right
        layers.RandomRotation(0.1),         # rotate ±10 % of 2π radians
        layers.RandomZoom(0.1),             # zoom in/out by up to 10 %
    ],
    name="data_augmentation",
)

# ── Full Sequential model ─────────────────────────────────
model = keras.Sequential(
    [
        keras.Input(shape=(*IMAGE_SIZE, 3)),   # explicit Input layer for clean summary

        # --- Augmentation (training only) & Normalisation ---
        data_augmentation,
        layers.Rescaling(1.0 / 255),           # scale pixels from [0,255] → [0,1]

        # --- Convolutional Block 1: 16 filters ---
        layers.Conv2D(16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(),

        # --- Convolutional Block 2: 32 filters ---
        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(),

        # --- Convolutional Block 3: 64 filters ---
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(),

        # --- Classifier head ---
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),                   # regularisation: randomly zero 30 % of units
        layers.Dense(num_classes, activation="softmax"),  # one score per class
    ],
    name="flower_cnn",
)

model.summary()


# ============================================================
# SECTION 6 — COMPILE & TRAIN
# ============================================================

print("\n" + "="*60)
print("SECTION 6 — COMPILE & TRAIN")
print("="*60)

model.compile(
    optimizer="adam",                            # adaptive learning-rate optimiser
    loss="sparse_categorical_crossentropy",      # integer labels → use sparse version
    metrics=["accuracy"],
)

print(f"\nTraining for {EPOCHS} epochs …\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
)


# ============================================================
# SECTION 7 — PLOT & SAVE TRAINING CURVES
# ============================================================

print("\n" + "="*60)
print("SECTION 7 — TRAINING CURVES")
print("="*60)

acc      = history.history["accuracy"]
val_acc  = history.history["val_accuracy"]
loss     = history.history["loss"]
val_loss = history.history["val_loss"]
epochs_range = range(1, EPOCHS + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ── Accuracy subplot ─────────────────────────────────────
ax1.plot(epochs_range, acc,     label="Train Accuracy",      marker="o")
ax1.plot(epochs_range, val_acc, label="Validation Accuracy", marker="o")
ax1.set_title("Training vs Validation Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── Loss subplot ─────────────────────────────────────────
ax2.plot(epochs_range, loss,     label="Train Loss",      marker="o")
ax2.plot(epochs_range, val_loss, label="Validation Loss", marker="o")
ax2.set_title("Training vs Validation Loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle("Flower CNN — Training History", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "training_curves.png"), bbox_inches="tight")
plt.show()
print("Saved training curves → training_curves.png")


# ============================================================
# SECTION 8 — EVALUATE ON VALIDATION SET
# ============================================================

print("\n" + "="*60)
print("SECTION 8 — FINAL EVALUATION")
print("="*60)

val_loss_final, val_acc_final = model.evaluate(val_ds, verbose=1)
print(f"\nFinal Validation Loss     : {val_loss_final:.4f}")
print(f"Final Validation Accuracy : {val_acc_final * 100:.2f}%")


# ============================================================
# SECTION 9 — PREDICT ON A SINGLE SAMPLE IMAGE
# ============================================================

print("\n" + "="*60)
print("SECTION 9 — SINGLE IMAGE PREDICTION")
print("="*60)

# ── Load and pre-process the sample image ────────────────
img_pil = tf.keras.utils.load_img(SAMPLE_IMAGE_PATH, target_size=IMAGE_SIZE)
img_array = tf.keras.utils.img_to_array(img_pil)   # shape: (180, 180, 3), float32
img_batch = np.expand_dims(img_array, axis=0)       # shape: (1, 180, 180, 3)

# ── Run inference ─────────────────────────────────────────
# model.predict() uses training=False, so augmentation layers are inactive
predictions = model.predict(img_batch, verbose=0)   # shape: (1, num_classes)
scores      = predictions[0]                        # shape: (num_classes,)
pred_index  = np.argmax(scores)
pred_class  = class_names[pred_index]
confidence  = scores[pred_index] * 100

print(f"\nSample image : {SAMPLE_IMAGE_PATH}")
print(f"Predicted    : {pred_class}  ({confidence:.1f}% confidence)")

# Top-3 predictions for context
top3_indices = np.argsort(scores)[::-1][:3]
print("\nTop-3 predictions:")
for rank, idx in enumerate(top3_indices, start=1):
    print(f"  {rank}. {class_names[idx]:<15} {scores[idx]*100:.1f}%")

# ── Display the image with prediction label ───────────────
plt.figure(figsize=(5, 5))
plt.imshow(img_pil)
plt.title(
    f"Predicted: {pred_class}\nConfidence: {confidence:.1f}%",
    fontsize=13,
    color="darkgreen" if pred_class == "daisy" else "firebrick",
)
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "prediction_result.png"), bbox_inches="tight")
plt.show()
print("Saved prediction result → prediction_result.png")

print("\n" + "="*60)
print("All done!")
print("="*60)
