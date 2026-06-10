# GAN COMPLETE - NO-ERROR VERSION

import pandas as pd 
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

# ------------------------------------------------------------------
# STEP 1: Load & preprocess UNSW-NB15
# ------------------------------------------------------------------
print("Loading UNSW-NB15 dataset...")
train_df = pd.read_csv("UNSW_NB15_training-set.csv")
test_df  = pd.read_csv("UNSW_NB15_testing-set.csv")
data = pd.concat([train_df, test_df], ignore_index=True)

data.fillna(0, inplace=True)

# Encode categoricals
le = LabelEncoder()
cat_cols = data.select_dtypes(include=["object"]).columns
for col in cat_cols:
    data[col] = le.fit_transform(data[col].astype(str))

# Label column
if "label" in data.columns:
    label_col = "label"
elif "Label" in data.columns:
    label_col = "Label"
else:
    raise ValueError("No label / Label column found")

X = data.drop(label_col, axis=1)
y = data[label_col].values

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------------------------------
# STEP 2: Feature selection (Top 15 by abs correlation)
# ------------------------------------------------------------------
print("Feature selection...")
X_df = pd.DataFrame(X_scaled, columns=X.columns)
X_df["target"] = y

corr = X_df.corr()["target"].abs().sort_values(ascending=False)
feature_cols = corr.index[1:16].tolist()   # skip 'target' itself

selected_features = X_df[feature_cols].values   # numpy array
y_selected = X_df["target"].values

print(f"Selected {len(feature_cols)} features, shape = {selected_features.shape}")

# Normal samples for GAN
normal_mask = y_selected == 0
normal_data = selected_features[normal_mask]
print(f"Normal samples: {normal_data.shape[0]}")

# ------------------------------------------------------------------
# STEP 3: Train/test split for classifier
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    selected_features, y_selected,
    test_size=0.2, random_state=42, stratify=y_selected
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

input_dim = X_train.shape[1]
latent_dim = 20

# ------------------------------------------------------------------
# STEP 4: Build GAN (Generator + Discriminator)
# ------------------------------------------------------------------
# Generator
generator = Sequential([
    Input(shape=(latent_dim,)),
    Dense(64, activation="relu"),
    Dense(128, activation="relu"),
    Dense(input_dim, activation="tanh")
])

# Discriminator
discriminator = Sequential([
    Input(shape=(input_dim,)),
    Dense(128, activation="relu"),
    Dense(64, activation="relu"),
    Dense(1, activation="sigmoid")
])
discriminator.compile(
    loss="binary_crossentropy",
    optimizer=Adam(0.0002),
    metrics=["accuracy"]
)

# GAN = generator + frozen discriminator
discriminator.trainable = False
gan = Sequential([
    Input(shape=(latent_dim,)),
    generator,
    discriminator
])
gan.compile(loss="binary_crossentropy", optimizer=Adam(0.0002))

print("GAN models built successfully!")

# ------------------------------------------------------------------
# STEP 5: Train GAN on normal data
# ------------------------------------------------------------------
batch_size = max(32, min(64, normal_data.shape[0] // 4))
epochs = 500

d_losses = []
g_losses = []

print(f"Training GAN (epochs={epochs}, batch={batch_size})...")

for epoch in range(epochs):
    # 1) Train Discriminator
    idx = np.random.randint(0, normal_data.shape[0], batch_size)
    real_samples = normal_data[idx]

    noise = np.random.normal(0, 1, (batch_size, latent_dim))
    fake_samples = generator.predict(noise, verbose=0)

    real_labels = np.ones((batch_size, 1))
    fake_labels = np.zeros((batch_size, 1))

    d_loss_real = discriminator.train_on_batch(real_samples, real_labels)
    d_loss_fake = discriminator.train_on_batch(fake_samples, fake_labels)

    # handle list/tuple or scalar
    d_loss_real_val = d_loss_real[0] if isinstance(d_loss_real, (list, tuple)) else d_loss_real
    d_loss_fake_val = d_loss_fake[0] if isinstance(d_loss_fake, (list, tuple)) else d_loss_fake

    d_loss = 0.5 * (d_loss_real_val + d_loss_fake_val)
    d_losses.append(d_loss)

    # 2) Train Generator (through GAN)
    noise = np.random.normal(0, 1, (batch_size, latent_dim))
    trick_labels = np.ones((batch_size, 1))  # want discriminator to say "real"

    g_loss = gan.train_on_batch(noise, trick_labels)
    g_loss_val = g_loss[0] if isinstance(g_loss, (list, tuple)) else g_loss
    g_losses.append(g_loss_val)

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: D_loss={d_loss:.4f}, G_loss={g_loss_val:.4f}")

print("GAN training finished.")

# ------------------------------------------------------------------
# STEP 6: Generate synthetic normal data & augment
# ------------------------------------------------------------------
n_synthetic = X_train.shape[0]
noise = np.random.normal(0, 1, (n_synthetic, latent_dim))
synthetic_normal = generator.predict(noise, verbose=0)

print(f"Generated synthetic normals: {synthetic_normal.shape[0]}")

# Augment: add synthetic normals with label 0
X_train_aug = np.vstack([X_train, synthetic_normal])
y_train_aug = np.hstack([y_train, np.zeros(n_synthetic)])

# ------------------------------------------------------------------
# STEP 7: Train classifier on augmented data
# ------------------------------------------------------------------
print("Training classifier on augmented data...")

classifier = Sequential([
    Input(shape=(input_dim,)),
    Dense(128, activation="relu"),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])
classifier.compile(loss="binary_crossentropy", optimizer=Adam(0.001), metrics=["accuracy"])

classifier.fit(
    X_train_aug, y_train_aug,
    epochs=15,
    batch_size=128,
    verbose=1
)

# ------------------------------------------------------------------
# STEP 8: Evaluation
# ------------------------------------------------------------------
print("\n=== EVALUATION ===")
y_pred_prob = classifier.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# ------------------------------------------------------------------
# STEP 9: Graphs
# ------------------------------------------------------------------
print("Creating graphs...")

# Graph 1: Real vs synthetic distribution (first feature)
plt.figure(figsize=(10, 6))
plt.hist(normal_data[:, 0], bins=30, alpha=0.6, label="Real Normal", color="blue")
plt.hist(synthetic_normal[:2000, 0], bins=30, alpha=0.6, label="Synthetic Normal", color="red")
plt.title("Feature Distribution: Real vs GAN Synthetic")
plt.xlabel("Feature value")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("gan_1_distribution.png", dpi=300)
plt.show()

# Graph 2: Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"])
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(cmap="Blues", ax=ax, colorbar=False)
plt.title("GAN-Augmented Classifier: Confusion Matrix")
plt.tight_layout()
plt.savefig("gan_2_confusion.png", dpi=300)
plt.show()

# Graph 3: Precision / Recall / F1 bar plot
plt.figure(figsize=(8, 6))
metrics = [precision, recall, f1]
labels = ["Precision", "Recall", "F1-score"]
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
plt.bar(labels, metrics, color=colors, edgecolor="black")
plt.ylim(0, 1)
for i, v in enumerate(metrics):
    plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
plt.title("GAN-Augmented Model Performance")
plt.tight_layout()
plt.savefig("gan_3_metrics.png", dpi=300)
plt

