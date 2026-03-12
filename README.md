# ML Classification Projects

Three machine learning classification projects covering tabular, image, and video data.

---

## Projects

### 01 — Tabular Classification
Cardiovascular disease prediction using structured patient data.

- **Script:** `cardio_ml.py`
- **Models:** Logistic Regression, Random Forest
- **Dataset:** `cardio_data_standardized.csv`
- **Outputs:** confusion matrices, feature importance chart

```bash
cd 01_tabular_classification
python3 cardio_ml.py
```

---

### 02 — Image Classification
Flower species classification using a CNN trained on 180×180 images.

- **Script:** `flower_classifier.py`
- **Model:** Custom CNN with data augmentation (TensorFlow/Keras)
- **Dataset:** `flowers/train/` and `flowers/validation/` (5 classes)
- **Outputs:** sample grid, training curves, prediction result

```bash
cd 02_image_classification
python3 flower_classifier.py
```

---

### 03 — Video Classification
Violence detection from short video clips using a CNN-LSTM model.

- **Script:** `violence_classifier.py`
- **Model:** TimeDistributed CNN + LSTM (TensorFlow/Keras)
- **Dataset:** `violence_dataset/files/aggressive/` and `.../non_aggressive/`
- **Outputs:** sample frames, training curves, prediction result

```bash
cd 03_video_classification
python3 violence_classifier.py
```

---

## Setup

```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn pandas seaborn
```

## Requirements

- Python 3.10+
- TensorFlow 2.x
- scikit-learn, pandas, numpy, matplotlib, seaborn, opencv-python
