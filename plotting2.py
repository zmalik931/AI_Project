import matplotlib.pyplot as plt
import numpy as np

# ================================
# MODEL PERFORMANCE VALUES
# ================================

models = ["CNN + MFCC", "LSTM + MelSpec", "BEATs Fine-Tuned"]

# CNN assumed = 0
accuracy = [93.23, 85.0, 97.0]
precision = [92.35, 83.7, 97.4]
recall = [93.10, 84.0, 97.4]
f1 = [92.70, 85.0, 97.3]
val_loss = [0.15, 0.43, 0.06]

# ================================
# BAR CHART SETTINGS
# ================================

x = np.arange(len(models))
width = 0.15  # width of each bar

plt.figure(figsize=(12,6))

plt.bar(x - 2*width, accuracy, width, label="Accuracy (%)")
plt.bar(x - width, precision, width, label="Precision (%)")
plt.bar(x, recall, width, label="Recall (%)")
plt.bar(x + width, f1, width, label="F1-Score (%)")
plt.bar(x + 2*width, val_loss, width, label="Val Loss")

plt.xticks(x, models, rotation=15)
plt.ylabel("Metric Value")
plt.title("Performance Comparison of Baseline Models")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("performance_comparison.png", dpi=300)
plt.show()
