# STEP 3-7 COMPLETE: Feature Selection + Sequence Creation + CNN

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score, accuracy_score,
    roc_curve, auc
)
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# -------------------------------------------------------
# 1) LOAD & PREPROCESS UNSW-NB15
# -------------------------------------------------------
print("Loading UNSW-NB15 dataset...")
train_df = pd.read_csv("UNSW_NB15_training-set.csv")
test_df  = pd.read_csv("UNSW_NB15_testing-set.csv")
data = pd.concat([train_df, test_df], ignore_index=True)

data.fillna(0, inplace=True)

# Encode categorical columns
le = LabelEncoder()
cat_cols = data.select_dtypes(include=["object"]).columns
for col in cat_cols:
    data[col] = le.fit_transform(data[col].astype(str))

# Decide label column
if "label" in data.columns:
    label_col = "label"
elif "Label" in data.columns:
    label_col = "Label"
else:
    raise ValueError("No label/Label column found in dataset")

X = data.drop(label_col, axis=1)
y = data[label_col].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------------------------------1
# 2) FEATURE SELECTION (TOP 15)
# -------------------------------------------------------
X_df = pd.DataFrame(X_scaled, columns=X.columns)
X_df["target"] = y

corr = X_df.corr()["target"].abs().sort_values(ascending=False)
feature_cols = corr.index[1:16].tolist()  # skip 'target'

selected_features = X_df[feature_cols]
y_selected = X_df["target"].values

print(f"Selected features: {len(feature_cols)}")
print("selected_features shape:", selected_features.shape)

# -------------------------------------------------------
# 3) CREATE SEQUENCES FOR CNN/RNN
# -------------------------------------------------------
SEQUENCE_LENGTH = 10

def create_sequences(features_df, labels, seq_len):
    X_seq = []
    y_seq = []
    # we assume temporal order as current dataframe order
    for i in range(len(features_df) - seq_len):
        X_seq.append(features_df.iloc[i:i+seq_len].values)
        y_seq.append(labels[i + seq_len])
    return np.array(X_seq), np.array(y_seq)

print("Creating sequences...")
X_sequences, y_sequences = create_sequences(selected_features, y_selected, SEQUENCE_LENGTH)
print("X_sequences shape:", X_sequences.shape)  # (samples, timesteps, features)
print("y_sequences shape:", y_sequences.shape)

# -------------------------------------------------------
# 4) TRAIN / TEST SPLIT
# -------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_sequences, y_sequences,
    test_size=0.2,
    random_state=42,
    stratify=y_sequences
)

print("Train:", X_train.shape, " Test:", X_test.shape)

# -------------------------------------------------------
# 5) BUILD CNN MODEL
# -------------------------------------------------------
cnn_model = Sequential()
cnn_model.add(
    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu",
        input_shape=(X_train.shape[1], X_train.shape[2])
    )
)
cnn_model.add(MaxPooling1D(pool_size=2))
cnn_model.add(Dropout(0.3))

cnn_model.add(Conv1D(filters=32, kernel_size=3, activation="relu"))
cnn_model.add(MaxPooling1D(pool_size=2))
cnn_model.add(Dropout(0.3))

cnn_model.add(Flatten())
cnn_model.add(Dense(64, activation="relu"))
cnn_model.add(Dense(1, activation="sigmoid"))

cnn_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

cnn_model.summary()

# -------------------------------------------------------
# 6) TRAIN CNN
# -------------------------------------------------------
history = cnn_model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_data=(X_test, y_test),
    verbose=1
)

# -------------------------------------------------------
# 7) PLOTS: ACCURACY & LOSS
# -------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("CNN Accuracy Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("CNN Loss Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------------------------------------------
# 8) METRICS: ACC, PRECISION, RECALL, F1
# -------------------------------------------------------
y_pred_prob = cnn_model.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n=== CNN PERFORMANCE METRICS ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["Normal", "Attack"])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Confusion Matrix - CNN")
plt.tight_layout()
plt.show()
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - CNN")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
print("\nTraining complete. CNN model ready.")