# STEP 6: RNN Local Model Training - SEPARATE GRAPHS
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay,
                             precision_score, recall_score, f1_score, classification_report)

# SAMPLE DATA (Replace with your actual data)
print("Generating sample data...")
np.random.seed(42)
timesteps, features, samples = 50, 10, 1000
X_sequences = np.random.randn(samples, timesteps, features) * 0.5
y_sequences = np.random.randint(0, 2, samples)
print(f"Data shape: X={X_sequences.shape}, y={y_sequences.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_sequences, y_sequences, test_size=0.2, random_state=42
)

# RNN Model
model = Sequential([
    SimpleRNN(64, input_shape=(X_train.shape[1], X_train.shape[2]), activation='tanh'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer=Adam(0.001), metrics=['accuracy'])
print("\nModel Summary:")
model.summary()

# Training
print("\n Training started...")
history = model.fit(X_train, y_train, epochs=10, batch_size=64, 
                   validation_data=(X_test, y_test), verbose=1)

# Predictions & Metrics
print("\n📊 Calculating metrics...")
y_pred_prob = model.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))
print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")

# 🔥 GRAPH 1: ACCURACY CURVE
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], 'b-', linewidth=3, label='Train Accuracy')
plt.plot(history.history['val_accuracy'], 'r-', linewidth=3, label='Validation Accuracy')
plt.title('RNN Accuracy Curve', fontsize=16, fontweight='bold')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('1_accuracy_curve.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ 1. Accuracy curve saved!")

# 🔥 GRAPH 2: LOSS CURVE  
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], 'b-', linewidth=3, label='Train Loss')
plt.plot(history.history['val_loss'], 'r-', linewidth=3, label='Validation Loss')
plt.title('RNN Loss Curve', fontsize=16, fontweight='bold')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('2_loss_curve.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ 2. Loss curve saved!")

# 🔥 GRAPH 3: CONFUSION MATRIX
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"])
disp.plot(cmap='Blues')
plt.title('RNN Confusion Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('3_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ 3. Confusion Matrix saved!")

# 🔥 GRAPH 4: ROC CURVE
plt.figure(figsize=(8, 6))
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, 'b-', linewidth=3, label=f'ROC Curve (AUC = {roc_auc:.3f})')
plt.plot([0,1], [0,1], 'k--', alpha=0.7, linewidth=2)
plt.title('RNN ROC Curve', fontsize=16, fontweight='bold')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('4_roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()
print(" 4. ROC Curve saved!")

# 🔥 GRAPH 5: METRICS BAR CHART
plt.figure(figsize=(10, 6))
metrics = [precision, recall, f1]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
bars = plt.bar(['Precision', 'Recall', 'F1-Score'], metrics, 
               color=colors, alpha=0.8, edgecolor='black', linewidth=2)
plt.ylim(0, 1)
plt.title('RNN Model Metrics', fontsize=16, fontweight='bold')
plt.ylabel('Score', fontsize=12)
for bar, val in zip(bars, metrics):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
             f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig('5_metrics_bar.png', dpi=300, bbox_inches='tight')
plt.show()
print(" 5. Metrics Bar Chart saved!")

# SAVE MODEL
model.save('rnn_local_model.h5')
print(" ALL 5 GRAPHS SAVED SEPARATELY!")
print(" Files created:")
print("   1_accuracy_curve.png")
print("   2_loss_curve.png") 
print("   3_confusion_matrix.png")
print("   4_roc_curve.png")
print("   5_metrics_bar.png")
print("   rnn_local_model.h5")
