# =============================================================================
# Cardiovascular Disease Prediction - Machine Learning Pipeline
# =============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# SECTION 1: LOAD DATA
# =============================================================================

print("=" * 60)
print("SECTION 1: LOADING DATA")
print("=" * 60)

df = pd.read_csv(os.path.join(os.path.dirname(__file__), "cardio_data_standardized.csv"))
print(f"Dataset loaded successfully. Shape: {df.shape}")

# =============================================================================
# SECTION 2: EXPLORE DATA
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 2: DATA EXPLORATION")
print("=" * 60)

# Shape and column types
print("\n--- Column Data Types ---")
print(df.dtypes)

# Missing values
print("\n--- Missing Values per Column ---")
missing = df.isnull().sum()
print(missing[missing >= 0].to_string())

# Class distribution of the target variable
print("\n--- Target Class Distribution (cardio) ---")
class_counts = df["cardio"].value_counts()
class_pct = df["cardio"].value_counts(normalize=True) * 100
dist_df = pd.DataFrame({"Count": class_counts, "Percentage (%)": class_pct.round(2)})
dist_df.index = dist_df.index.map({0: "No Disease (0)", 1: "Has Disease (1)"})
print(dist_df.to_string())

# =============================================================================
# SECTION 3: PREPROCESS DATA
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 3: PREPROCESSING")
print("=" * 60)

# Drop irrelevant or redundant columns
# bp_category_encoded is now numeric so we keep it; drop only id and the raw text bp_category
cols_to_drop = ["id", "bp_category"]
existing_cols_to_drop = [c for c in cols_to_drop if c in df.columns]
df = df.drop(columns=existing_cols_to_drop)
print(f"Dropped columns: {existing_cols_to_drop}")
print(f"Remaining shape: {df.shape}")

# Handle missing values — fill numeric columns with their median
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
missing_before = df[numeric_cols].isnull().sum().sum()
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
missing_after = df.isnull().sum().sum()
print(f"Missing values before fill: {missing_before} | after fill: {missing_after}")

# Separate features and target
X = df.drop(columns=["cardio"])
y = df["cardio"]
print(f"\nFeatures shape: {X.shape}")
print(f"Target shape:   {y.shape}")
print(f"Feature columns: {list(X.columns)}")

# =============================================================================
# SECTION 4: SPLIT DATA
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 4: TRAIN/TEST SPLIT (80/20)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set:   {X_train.shape[0]} samples")
print(f"Test set:       {X_test.shape[0]} samples")

# Scale features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("Features scaled with StandardScaler.")

# =============================================================================
# SECTION 5: TRAIN MODELS
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 5: TRAINING MODELS")
print("=" * 60)

# --- Logistic Regression ---
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
print("Logistic Regression trained.")

# --- Random Forest Classifier ---
print("Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
print("Random Forest trained.")

# =============================================================================
# SECTION 6: EVALUATE MODELS
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 6: MODEL EVALUATION")
print("=" * 60)

def evaluate_model(name, model, X_test, y_test):
    """Print accuracy, precision, recall, F1, and full classification report."""
    y_pred = model.predict(X_test)
    print(f"\n{'─' * 50}")
    print(f"  {name}")
    print(f"{'─' * 50}")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-Score : {f1_score(y_test, y_pred):.4f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred,
                                target_names=["No Disease", "Has Disease"]))
    return y_pred

lr_preds = evaluate_model("Logistic Regression", lr_model, X_test_scaled, y_test)
rf_preds = evaluate_model("Random Forest",       rf_model, X_test_scaled, y_test)

# =============================================================================
# SECTION 7: VISUALIZE — CONFUSION MATRICES & FEATURE IMPORTANCE
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 7: VISUALIZATIONS")
print("=" * 60)

def plot_confusion_matrix(name, y_test, y_pred, filename):
    """Plot and save a styled confusion matrix as a PNG."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease", "Has Disease"],
        yticklabels=["No Disease", "Has Disease"],
        ax=ax, linewidths=0.5, linecolor="gray"
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved confusion matrix: {filename}")

_out = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(_out, exist_ok=True)
plot_confusion_matrix("Logistic Regression", y_test, lr_preds, os.path.join(_out, "cm_logistic_regression.png"))
plot_confusion_matrix("Random Forest",       y_test, rf_preds, os.path.join(_out, "cm_random_forest.png"))

# --- Feature Importance from Random Forest ---
feature_names = X.columns.tolist()
importances   = rf_model.feature_importances_
sorted_idx    = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
colors = sns.color_palette("viridis", len(feature_names))
bars = ax.bar(
    range(len(feature_names)),
    importances[sorted_idx],
    color=[colors[i] for i in range(len(feature_names))]
)
ax.set_xticks(range(len(feature_names)))
ax.set_xticklabels([feature_names[i] for i in sorted_idx], rotation=45, ha="right", fontsize=10)
ax.set_xlabel("Feature", fontsize=12)
ax.set_ylabel("Importance Score", fontsize=12)
ax.set_title("Random Forest — Feature Importance", fontsize=14, fontweight="bold")

# Annotate each bar with its value
for bar, imp in zip(bars, importances[sorted_idx]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{imp:.3f}", ha="center", va="bottom", fontsize=8
    )

plt.tight_layout()
plt.savefig(os.path.join(_out, "feature_importance_random_forest.png"), dpi=150)
plt.close()
print("Saved feature importance chart: feature_importance_random_forest.png")

# =============================================================================
# SECTION 8: SINGLE SAMPLE PREDICTION
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 8: SINGLE SAMPLE PREDICTION")
print("=" * 60)

# Build one sample from the first row of X_test (realistic, unseen data)
sample_index  = X_test.index[0]
sample_raw    = X_test.loc[[sample_index]]          # DataFrame shape (1, n_features)
sample_scaled = scaler.transform(sample_raw)         # Scale using the fitted scaler

# Predict class and probability
pred_class = rf_model.predict(sample_scaled)[0]
pred_proba = rf_model.predict_proba(sample_scaled)[0]  # [P(no disease), P(disease)]

print("\n--- Input Sample ---")
for col, val in zip(feature_names, sample_raw.values[0]):
    print(f"  {col:<25} {val}")

print(f"\n--- Prediction Results (Random Forest) ---")
print(f"  Predicted Class  : {pred_class} ({'Has Cardiovascular Disease' if pred_class == 1 else 'No Cardiovascular Disease'})")
print(f"  Probability Scores:")
print(f"    No Disease  (0): {pred_proba[0]:.4f} ({pred_proba[0]*100:.1f}%)")
print(f"    Has Disease (1): {pred_proba[1]:.4f} ({pred_proba[1]*100:.1f}%)")

actual_label = y_test.loc[sample_index]
print(f"\n  Actual Label     : {actual_label} ({'Has Cardiovascular Disease' if actual_label == 1 else 'No Cardiovascular Disease'})")
print(f"  Prediction {'CORRECT ✓' if pred_class == actual_label else 'INCORRECT ✗'}")

print("\n" + "=" * 60)
print("Pipeline complete. All outputs saved.")
print("=" * 60)
