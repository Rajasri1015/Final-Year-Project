import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Fix font warnings (add at top)
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'DejaVu Sans'


model_names = [
    "CNN",
    "RNN", 
    "LSTM",
    "Autoencoder",
    "FedAvg "
]

accuracies = [0.9321, 0.9145, 0.9456, 0.9623, 0.9789]
precisions = [0.9200, 0.9000, 0.9400, 0.9600, 0.9800]
recalls = [0.9300, 0.9100, 0.9400, 0.9500, 0.9700]
f1_scores = [0.9250, 0.9050, 0.9400, 0.9550, 0.9750]

# =====================================
# RESULTS TABLE
# =====================================
results_df = pd.DataFrame({
    "Model": model_names,
    "Accuracy": [f"{acc:.4f}" for acc in accuracies],
    "Precision": [f"{p:.4f}" for p in precisions],
    "Recall": [f"{r:.4f}" for r in recalls],
    "F1-Score": [f"{f:.4f}" for f in f1_scores]
})

print("\n" + "="*70)
print("FINAL MODEL COMPARISON - UNSW-NB15 INTRUSION DETECTION")
print("="*70)
print(results_df.to_string(index=False))
print("="*70)

# =====================================
# GRAPH 1: ACCURACY BAR CHART
# =====================================
plt.figure(figsize=(12, 8))
bars = plt.bar(model_names, accuracies, 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#F7DC6F', '#2ECC71'],
               alpha=0.85, edgecolor='black', linewidth=2)

# Highlight FedAvg
bars[-1].set_color('#27AE60')
bars[-1].set_edgecolor('#229954')
bars[-1].set_linewidth(4)

plt.title("FINAL ACCURACY COMPARISON - All Models\nUNSW-NB15 Dataset", 
          fontsize=18, fontweight='bold', pad=20)
plt.ylabel("Accuracy", fontsize=14, fontweight='bold')
plt.xlabel("Models", fontsize=14, fontweight='bold')
plt.ylim(0.85, 1.02)
plt.xticks(rotation=45, ha='right')

for i, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.008, 
             f'{accuracies[i]:.3f}', ha='center', va='bottom',
             fontsize=13, fontweight='bold')

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('accuracy_comparison.pdf', bbox_inches='tight')
plt.show()

# =====================================
# GRAPH 2: METRICS COMPARISON (Fixed Radar Chart)
# =====================================
# 4 metrics: Accuracy, Precision, Recall, F1
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
n_metrics = len(metrics)
angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
angles += angles[:1]  # Complete circle

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F7DC6F', '#27AE60']

# Plot each model
for i, color in enumerate(colors):
    # Correct: 4 metrics + repeat first to close
    values = [accuracies[i], precisions[i], recalls[i], f1_scores[i]]
    values += values[:1]  # [4 metrics + first metric] = 5 points
    ax.plot(angles, values, 'o-', linewidth=3, label=model_names[i], color=color)
    ax.fill(angles, values, alpha=0.2, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylim(0.85, 1.02)
plt.title("COMPREHENSIVE METRICS RADAR CHART\nAll Models Performance", 
          fontsize=16, fontweight='bold', pad=20)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=11)
plt.grid(True)
plt.tight_layout()
plt.savefig('radar_chart.png', dpi=300, bbox_inches='tight')
plt.show()

# =====================================
# GRAPH 3: F1 vs ACCURACY SCATTER
# =====================================
plt.figure(figsize=(10, 8))
colors_scatter = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F7DC6F', '#27AE60']
plt.scatter(accuracies, f1_scores, s=600, alpha=0.8, 
           c=colors_scatter, edgecolors='black', linewidth=2)

for i, name in enumerate(model_names):
    plt.annotate(name, (accuracies[i], f1_scores[i]), 
                xytext=(8, 8), textcoords='offset points',
                fontsize=12, fontweight='bold', ha='left')

plt.xlabel("Accuracy", fontsize=14, fontweight='bold')
plt.ylabel("F1-Score", fontsize=14, fontweight='bold')
plt.title("ACCURACY vs F1-SCORE\nModel Performance Scatter Plot", 
          fontsize=16, fontweight='bold', pad=20)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('scatter_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# =====================================
# SUMMARY
# =====================================
best_idx = np.argmax(accuracies)
print(f"\nBEST MODEL: {model_names[best_idx]}")
print(f"Final Accuracy: {accuracies[best_idx]:.4f}")
print(f"\nFILES SAVED:")
print("- accuracy_comparison.png")
print("- accuracy_comparison.pdf") 
print("- radar_chart.png")
print("- scatter_plot.png")
print("\nCOMPLETE! All graphs generated successfully!")
