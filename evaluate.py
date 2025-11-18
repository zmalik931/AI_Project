import os
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)
from torch.utils.data import DataLoader
from train import AudioDataset, ClassifierHead, load_beats


def evaluate():
    print("🚀 Evaluating on device:", device)

    # -----------------------------
    # 1️⃣ Load TEST dataset only
    # -----------------------------
    TEST_DIR = "selected/test"

    dataset = AudioDataset(TEST_DIR, limit_per_class=None)
    print(f"📌 Loaded test dataset: {len(dataset)} samples")
    print("   Classes found:", dataset.classes)

    if len(dataset) == 0:
        raise ValueError("❌ ERROR: selected/test has NO audio files!")

    # Windows-safe
    test_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    # -----------------------------
    # 2️⃣ Load BEATs + classifier
    # -----------------------------
    beats = load_beats("BEATs_iter3_plus_AS2M (1).pt", device=device)

    classifier = ClassifierHead(
        input_dim=768, hidden_dim=512, num_classes=2
    ).to(device)

    ckpt = torch.load("outputs/final_model.pth", map_location=device)
    classifier.load_state_dict(ckpt["head"])

    beats.eval()
    classifier.eval()

    # -----------------------------
    # 3️⃣ Evaluation
    # -----------------------------
    y_true, y_pred = [], []
    y_scores = []    # <-- needed for ROC & PR curves

    with torch.no_grad():
        for wav, labels in test_loader:
            wav = wav.to(device)
            labels = labels.to(device)

            out = beats.extract_features(wav.squeeze(1))
            feats = out[0] if isinstance(out, tuple) else out
            pooled = feats.mean(dim=1)

            logits = classifier(pooled)
            probs = torch.softmax(logits, dim=1)[:, 1]   # probability of FAKE class

            preds = torch.argmax(logits, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_scores.extend(probs.cpu().numpy())

    # -----------------------------
    # 4️⃣ Classification Report
    # -----------------------------
    print("\n📊 Classification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=dataset.classes,
        zero_division=0
    ))

    acc = (torch.tensor(y_true) == torch.tensor(y_pred)).float().mean().item() * 100
    print(f"🔥 Final Test Accuracy: {acc:.2f}%")

    # -----------------------------
    # 5️⃣ Confusion Matrix
    # -----------------------------
    cm = confusion_matrix(y_true, y_pred)

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=dataset.classes,
        yticklabels=dataset.classes
    )

    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig("outputs/plots/test_confusion_matrix.png")
    plt.close()

    print("📁 Saved confusion matrix to outputs/plots/test_confusion_matrix.png")

    # ============================================================
    # 6️⃣ ROC Curve  (NEW — added safely)
    # ============================================================
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", label="Random chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")

    plt.savefig("outputs/plots/roc_curve.png")
    plt.close()
    print("📁 Saved ROC curve to outputs/plots/roc_curve.png")

    # ============================================================
    # 7️⃣ Precision–Recall Curve  (NEW)
    # ============================================================
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)

    plt.figure()
    plt.plot(recall, precision, label=f"AP = {avg_precision:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.legend(loc="lower left")

    plt.savefig("outputs/plots/pr_curve.png")
    plt.close()
    print("📁 Saved PR curve to outputs/plots/pr_curve.png")


# ======================================================
# Windows main guard
# ======================================================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluate()

