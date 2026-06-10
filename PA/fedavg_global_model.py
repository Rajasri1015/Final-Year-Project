# COMPLETE FEDERATED LEARNING PIPELINE (5 SEPARATE GRAPHS)

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score
)
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ===============================================
# DATA PREPROCESSING (SAME AS BEFORE)
# ===============================================
print("Loading UNSW-NB15 dataset...")
train_df = pd.read_csv("UNSW_NB15_training-set.csv")
test_df  = pd.read_csv("UNSW_NB15_testing-set.csv")
data = pd.concat([train_df, test_df], ignore_index=True)

data.fillna(0, inplace=True)
le = LabelEncoder()
cat_cols = data.select_dtypes(include=["object"]).columns
for col in cat_cols:
    data[col] = le.fit_transform(data[col].astype(str))

label_col = "label" if "label" in data.columns else "Label"
X = data.drop(label_col, axis=1)
y = data[label_col].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Top 15 features
X_df = pd.DataFrame(X_scaled, columns=X.columns)
X_df["target"] = y
corr = X_df.corr()["target"].abs().sort_values(ascending=False)
feature_cols = corr.index[1:16].tolist()

selected_features = X_df[feature_cols]
y_selected = X_df["target"].values

# Create sequences
SEQUENCE_LENGTH = 10
def create_sequences(features_df, labels, seq_len):
    X_seq, y_seq = [], []
    for i in range(len(features_df) - seq_len):
        X_seq.append(features_df.iloc[i:i+seq_len].values)
        y_seq.append(labels[i + seq_len])
    return np.array(X_seq), np.array(y_seq)

X_sequences, y_sequences = create_sequences(selected_features, y_selected, SEQUENCE_LENGTH)
print("X_sequences shape:", X_sequences.shape)

# Split data for 3 clients + global test set
X_temp, X_test, y_temp, y_test = train_test_split(
    X_sequences, y_sequences, test_size=0.2, random_state=42, stratify=y_sequences
)

# Split temp into 3 clients (33% each)
X_client1, X_temp2, y_client1, y_temp2 = train_test_split(
    X_temp, y_temp, test_size=0.67, random_state=42, stratify=y_temp
)
X_client2, X_client3, y_client2, y_client3 = train_test_split(
    X_temp2, y_temp2, test_size=0.5, random_state=42, stratify=y_temp2
)

print(f"Client 1: {X_client1.shape}")
print(f"Client 2: {X_client2.shape}")
print(f"Client 3: {X_client3.shape}")
print(f"Test: {X_test.shape}")

# ===============================================
# CREATE 3 IDENTICAL LSTM CLIENT MODELS
# ===============================================
def create_lstm_model(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=False, input_shape=input_shape),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model

print("\n=== TRAINING 3 CLIENT LSTMs ===")

# Client models (identical architecture)
client1_model = create_lstm_model((X_client1.shape[1], X_client1.shape[2]))
client2_model = create_lstm_model((X_client2.shape[1], X_client2.shape[2]))
client3_model = create_lstm_model((X_client3.shape[1], X_client3.shape[2]))

# Train each client
client1_model.fit(X_client1, y_client1, epochs=10, batch_size=64, verbose=0)
client2_model.fit(X_client2, y_client2, epochs=10, batch_size=64, verbose=0)
client3_model.fit(X_client3, y_client3, epochs=10, batch_size=64, verbose=0)

# ===============================================
# FEDERATED AVERAGING (FedAvg)
# ===============================================
print("\n=== FEDERATED LEARNING (FedAvg) ===")

# Get client weights (same shape!)
client1_weights = client1_model.get_weights()
client2_weights = client2_model.get_weights()
client3_weights = client3_model.get_weights()

local_weights_list = [client1_weights, client2_weights, client3_weights]

def federated_average(weights_list):
    avg_weights = []
    for weights in zip(*weights_list):
        stacked_weights = np.array(weights)
        avg_weights.append(np.mean(stacked_weights, axis=0))
    return avg_weights

# Perform FedAvg
global_weights = federated_average(local_weights_list)
print("✅ Federated Averaging completed!")

# Create global model with averaged weights
global_model = create_lstm_model((X_test.shape[1], X_test.shape[2]))
global_model.set_weights(global_weights)

# ===============================================
# EVALUATE GLOBAL MODEL
# ===============================================
y_pred_prob = global_model.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n=== FEDERATED GLOBAL MODEL METRICS ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")

# Client accuracies
client1_acc = accuracy_score(y_client1, (client1_model.predict(X_client1, verbose=0) > 0.5).astype(int))
client2_acc = accuracy_score(y_client2, (client2_model.predict(X_client2, verbose=0) > 0.5).astype(int))
client3_acc = accuracy_score(y_client3, (client3_model.predict(X_client3, verbose=0) > 0.5).astype(int))

# ===============================================
# 5 SEPARATE GRAPHS (INDIVIDUAL FIGURES)
# ===============================================

# GRAPH 1: Client Models vs Federated Global Model (Bar Chart)
plt.figure(figsize=(10, 6))
models = ['Client1', 'Client2', 'Client3', 'FedAvg']
accuracies = [client1_acc, client2_acc, client3_acc, acc]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd']
plt.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
plt.title("Client Models vs Federated Global Model Accuracy", fontsize=16, fontweight='bold', pad=20)
plt.ylabel("Accuracy", fontsize=14)
plt.xlabel("Models", fontsize=14)
plt.ylim(0, 1.05)
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# GRAPH 2: FedAvg Global Model Metrics (Bar Chart)
plt.figure(figsize=(10, 6))
metrics = ['Precision', 'Recall', 'F1-score']
values = [prec, rec, f1]
colors = ['#17becf', '#bcbd22', '#d62728']
plt.bar(metrics, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
plt.title("FedAvg Global Model Metrics", fontsize=16, fontweight='bold', pad=20)
plt.ylabel("Score", fontsize=14)
plt.xlabel("Metrics", fontsize=14)
plt.ylim(0, 1.05)
for i, v in enumerate(values):
    plt.text(i, v + 0.015, f"{v:.3f}", ha='center', fontweight='bold', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# GRAPH 3: Client Data Distribution (Pie Chart)
plt.figure(figsize=(8, 8))
client_sizes = [len(y_client1), len(y_client2), len(y_client3)]
client_labels = ['Client 1', 'Client 2', 'Client 3']
colors = ['#ff9999','#66b3ff','#99ff99']
plt.pie(client_sizes, labels=client_labels, autopct='%1.1f%%', colors=colors, startangle=90)
plt.title("Client Data Distribution", fontsize=16, fontweight='bold', pad=20)
plt.axis('equal')
plt.tight_layout()
plt.show()

# GRAPH 4: Class Distribution in Test Set (Bar Chart)
plt.figure(figsize=(10, 6))
unique, counts = np.unique(y_test, return_counts=True)
plt.bar(['Normal', 'Attack'], counts, color=['#2ca02c', '#d62728'], alpha=0.8, edgecolor='black', linewidth=2)
plt.title("Test Set Class Distribution", fontsize=16, fontweight='bold', pad=20)
plt.ylabel("Number of Samples", fontsize=14)
plt.xlabel("Class", fontsize=14)
for i, v in enumerate(counts):
    plt.text(i, v + max(counts)*0.01, f"{v:,}", ha='center', fontweight='bold', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# GRAPH 5: Model Comparison (Horizontal Bar Chart)
plt.figure(figsize=(12, 6))
models_h = ['FedAvg Global', 'Client 3', 'Client 2', 'Client 1']
accs_h = [acc, client3_acc, client2_acc, client1_acc]
colors_h = ['#9467bd', '#2ca02c', '#ff7f0e', '#1f77b4']
plt.barh(models_h, accs_h, color=colors_h, alpha=0.8, edgecolor='black', linewidth=1.5)
plt.title("Model Accuracy Comparison (Horizontal)", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("Accuracy", fontsize=14)
plt.grid(axis='x', alpha=0.3)
for i, v in enumerate(accs_h):
    plt.text(v + 0.005, i, f"{v:.3f}", fontweight='bold', fontsize=12, va='center')
plt.tight_layout()
plt.show()

# Save global model
global_model.save("fedavg_global_model.h5")
print("\n✅ Saved: fedavg_global_model.h5")
print("✅ 5 SEPARATE GRAPHS GENERATED!")
print("✅ FEDERATED LEARNING COMPLETE!")
