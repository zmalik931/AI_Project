import os
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, random_split
from train import AudioDataset, AudioClassifier, load_beats  # reuse same definitions

# =========================================================
# 1️⃣ Setup
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Evaluating on device: {device}")

# Load dataset (same split as training: 60/40)
dataset = AudioDataset("selected", limit_per_class=None)
train_size = int(0.6 * len(dataset))
test_size = len(dataset) - train_size
_, test_dataset = random_split(dataset, [train_size, test_size])
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# Load model components
beats_model = load_beats().to(device)
classifier = AudioClassifier().to(device)

# Load fine-tuned weights
checkpoint = torch.load("outputs/model_finetuned.pth", map_location=device)
beats_model.load_state_dict(checkpoint["beats"], strict=False)
classifier.load_state_dict(checkpoint["classifier"], strict=False)

beats_model.eval()
classifier.eval()
print("✅ Loaded fine-tuned model successfully.")

# =========================================================
# 2️⃣ Evaluation
# =========================================================
y_true, y_pred = [], []

with torch.no_grad():
    for waveform, labels in test_loader:
        waveform, labels = waveform.to(device), labels.to(device)

        feats, _ = beats_model.extract_features(waveform)
        pooled = feats.mean(dim=1)
        outputs = classifier(pooled)

        _, preds = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# =========================================================
# 3️⃣ Report Results
# =========================================================
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, zero_division=0))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Fine-tuned BEATs Model")
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/confusion_matrix.png")
plt.close()

print("\n✅ Evaluation complete! Confusion matrix saved to outputs/confusion_matrix.png")
