#!/usr/bin/env python3
"""
evaluate_improved.py
Evaluation script for improved BEATs model on TEST data.

Usage:
 python evaluate_improved.py --model_path outputs/final_model.pth --test_dir selected_test --output_dir outputs_test
"""

import os
import argparse
import torch
import numpy as np
import torchaudio
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve,
    average_precision_score
)
from torch.utils.data import DataLoader, Dataset

from BEATs import BEATs, BEATsConfig

DEFAULT_SR = 16000
MAX_LEN = DEFAULT_SR * 4


# -------------------------------------------------------
# Dataset
# -------------------------------------------------------
class ClassifierHead(torch.nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, num_classes=2, dropout=0.3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)

class AudioDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        self.labels = []
        self.classes = sorted(os.listdir(root))
        
        print("Detected classes:", self.classes)

        for label, cls in enumerate(self.classes):
            class_dir = os.path.join(root, cls)
            for f in os.listdir(class_dir):
                if f.lower().endswith(".wav"):
                    self.samples.append(os.path.join(class_dir, f))
                    self.labels.append(label)

        print(f"Loaded {len(self.samples)} test samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]
        wav, sr = torchaudio.load(path)

        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)

        if sr != DEFAULT_SR:
            wav = torchaudio.transforms.Resample(sr, DEFAULT_SR)(wav)

        L = wav.size(1)
        if L < MAX_LEN:
            wav = torch.nn.functional.pad(wav, (0, MAX_LEN - L))
        else:
            wav = wav[:, :MAX_LEN]

        return wav, self.labels[idx]


# -------------------------------------------------------
# Load BEATs model
# -------------------------------------------------------
def load_model(model_path, checkpoint="BEATs_iter3_plus_AS2M (1).pt", device="cpu"):
    print("Loading BEATs backbone…")
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = BEATsConfig(cfg=ckpt["cfg"])
    beats = BEATs(cfg)
    beats.load_state_dict(ckpt["model"], strict=False)
    beats.to(device)
    beats.eval()

    print("Loading classifier head…")
    state = torch.load(model_path, map_location=device)

    head = ClassifierHead(input_dim=768, hidden_dim=512, num_classes=2).to(device)

    head.load_state_dict(state["head"])   # THIS WORKS NOW
    head.eval()


    return beats, head


# -------------------------------------------------------
# Evaluation
# -------------------------------------------------------
def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Using device:", device)
    print("Test directory:", args.test_dir)

    dataset = AudioDataset(args.test_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    beats, head = load_model(args.model_path, device=device)

    all_labels, all_preds, all_scores = [], [], []

    with torch.no_grad():
        for wav, labels in loader:
            wav = wav.to(device)
            labels = labels.to(device)

            out = beats.extract_features(wav.squeeze(1))
            feats = out[0] if isinstance(out, tuple) else out
            pooled = feats.mean(dim=1)

            logits = head(pooled)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            all_scores.extend(probs)

    os.makedirs(args.output_dir, exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(5,5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix (Test)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j,i,cm[i,j],ha="center",va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "test_confusion_matrix.png"))
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, all_scores)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve (Test)")
    plt.legend()
    plt.savefig(os.path.join(args.output_dir, "test_roc_curve.png"))
    plt.close()

    # Precision-Recall
    precision, recall, _ = precision_recall_curve(all_labels, all_scores)
    ap = average_precision_score(all_labels, all_scores)
    plt.figure()
    plt.plot(recall, precision, label=f"AP={ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curve (Test)")
    plt.legend()
    plt.savefig(os.path.join(args.output_dir, "test_pr_curve.png"))
    plt.close()

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=dataset.classes))

    print("\nSaved test plots to:", args.output_dir)


# -------------------------------------------------------
# CLI
# -------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_dir", type=str, required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="outputs_test")
    p.add_argument("--batch_size", type=int, default=16)
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    evaluate(args)
