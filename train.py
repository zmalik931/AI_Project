#!/usr/bin/env python3
"""
Final fixed BEATs fine-tuning script (ready-to-run)

Usage example:
 python train_beats_finetune.py \
   --data_dir ./selected \
   --checkpoint "BEATs_iter3_plus_AS2M (1).pt" \
   --output_dir outputs_beats \
   --unfreeze_last_n 4 \
   --phase1_epochs 5 \
   --phase2_epochs 10 \
   --batch_size 16 \
   --use_amp \
   --cache_features

Notes:
 - If GPU memory is limited, reduce --batch_size.
 - Caching embeddings (--cache_features) is strongly recommended for speed.
"""

import os
import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchaudio
from tqdm import tqdm

# BEATs implementation (your file)
from BEATs import BEATs, BEATsConfig

# plotting & metrics
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# -------------------------
# CONSTANTS
# -------------------------
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MAX_SECONDS = 4  # pad/crop audio to 4 seconds
MAX_LEN = DEFAULT_SAMPLE_RATE * DEFAULT_MAX_SECONDS  # 64000

# -------------------------
# Dataset
# -------------------------
class AudioDataset(Dataset):
    def __init__(self, root_dir, target_sr=DEFAULT_SAMPLE_RATE, limit_per_class=None):
        self.samples = []
        self.labels = []
        classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.classes = classes

        for label, cls in enumerate(classes):
            folder = os.path.join(root_dir, cls)
            if not os.path.isdir(folder):
                continue
            files = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]
            if limit_per_class:
                files = files[:limit_per_class]
            for f in files:
                self.samples.append(os.path.join(folder, f))
                self.labels.append(label)

        self.target_sr = target_sr
        print(f"Dataset: {root_dir} classes={self.classes} samples={len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]
        wav, sr = torchaudio.load(path)  # shape: [channels, samples]

        # Convert stereo -> mono
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.target_sr:
            wav = torchaudio.transforms.Resample(sr, self.target_sr)(wav)

        # Pad or crop to fixed length (MAX_LEN)
        L = wav.size(1)
        if L < MAX_LEN:
            pad_len = MAX_LEN - L
            wav = torch.nn.functional.pad(wav, (0, pad_len))
        elif L > MAX_LEN:
            start = (L - MAX_LEN) // 2
            wav = wav[:, start:start + MAX_LEN]

        return wav, self.labels[idx]

# -------------------------
# BEATs loader (robust)
# -------------------------
def load_beats(checkpoint_path="BEATs_iter3_plus_AS2M (1).pt", device="cpu", verbose=True):
    if verbose:
        print(f"🔹 Attempting to load BEATs checkpoint: {checkpoint_path}")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")

    # try to find config in checkpoint
    cfg_dict = None
    for key in ("cfg", "config", "args", "beat_cfg", "model_cfg"):
        if key in ckpt:
            cfg_dict = ckpt[key]
            if verbose:
                print(f"🔎 Found config under key '{key}' in checkpoint.")
            break

    if cfg_dict is None:
        # try nested dicts heuristically
        for candidate_key in ckpt.keys():
            try:
                candidate = ckpt[candidate_key]
            except Exception:
                continue
            if isinstance(candidate, dict) and any(k in candidate for k in ("input_patch_size", "embed_dim", "encoder_layers", "encoder_embed_dim")):
                cfg_dict = candidate
                if verbose:
                    print(f"🔎 Found plausible config under '{candidate_key}'.")
                break

    if cfg_dict is not None:
        if not isinstance(cfg_dict, dict):
            try:
                cfg_dict = vars(cfg_dict)
            except Exception:
                cfg_dict = getattr(cfg_dict, "__dict__", None) or dict(cfg_dict)
        cfg = BEATsConfig(cfg=cfg_dict)
    else:
        print("⚠️ WARNING: No config found in checkpoint. Using fallback defaults — verify these are correct!")
        cfg = BEATsConfig()
        if cfg.input_patch_size <= 0:
            cfg.input_patch_size = 16

    if verbose:
        print("BEATs config (key fields):")
        print(f"  input_patch_size: {cfg.input_patch_size}")
        print(f"  embed_dim: {cfg.embed_dim}")
        print(f"  encoder_layers: {cfg.encoder_layers}")
        print(f"  encoder_embed_dim: {cfg.encoder_embed_dim}")
        print(f"  encoder_ffn_embed_dim: {cfg.encoder_ffn_embed_dim}")
        print(f"  encoder_attention_heads: {cfg.encoder_attention_heads}")
        print(f"  conv_bias: {cfg.conv_bias}")

    model = BEATs(cfg)
    state_dict = ckpt.get("model", ckpt)
    try:
        model.load_state_dict(state_dict, strict=False)
    except Exception as e:
        print("⚠️ Warning while loading state_dict:", e)
        model.load_state_dict(state_dict, strict=False)

    model = model.to(device)
    model.eval()
    if verbose:
        print("✅ BEATs backbone created and weights loaded (device=%s)." % device)
    return model

# -------------------------
# Classifier head
# -------------------------
class ClassifierHead(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, num_classes=2, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# -------------------------
# Utilities
# -------------------------
def linear_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, cycles=0.5):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * 2 * cycles * progress))).item())
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def extract_and_cache_embeddings(beats, loader, device, cache_train_path, cache_test_path):
    beats.eval()
    feats_list = []
    labels_list = []
    with torch.no_grad():
        for wav, labels in tqdm(loader, desc="Caching BEATs features"):
            wav = wav.to(device)
            out = beats.extract_features(wav.squeeze(1))
            feats = out[0] if isinstance(out, tuple) else out
            pooled = feats.mean(dim=1).cpu()
            feats_list.append(pooled)
            labels_list.append(torch.tensor(labels))
    feats = torch.cat(feats_list, dim=0)
    labels = torch.cat(labels_list, dim=0).long()
    torch.save({"feats": feats, "labels": labels}, cache_train_path)
    return feats, labels

# -------------------------
# Evaluation
# -------------------------
def evaluate(beats, head, val_loader, device, use_cache=False):
    head.eval()
    total = 0
    correct = 0
    loss_fn = nn.CrossEntropyLoss()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            if use_cache:
                feats, labels = batch
                feats = feats.to(device)
                labels = labels.to(device)
            else:
                wav, labels = batch
                wav = wav.to(device); labels = labels.to(device)
                out = beats.extract_features(wav.squeeze(1))
                feats = out[0] if isinstance(out, tuple) else out
                feats = feats.mean(dim=1)

            logits = head(feats)
            loss = loss_fn(logits, labels)
            running_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = running_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    return avg_loss, acc, all_preds, all_labels

# -------------------------
# Train function
# -------------------------
def train_finetune(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    dataset = AudioDataset(args.data_dir, limit_per_class=None)
    labels = dataset.labels
    idx_by_label = {}
    for i, l in enumerate(labels):
        idx_by_label.setdefault(l, []).append(i)
    for k in idx_by_label:
        random.shuffle(idx_by_label[k])

    # Balanced 80/20 split
    train_indices = []
    test_indices = []
    for label, indices in idx_by_label.items():
        count = len(indices)
        split = int(0.8 * count)
        train_indices.extend(indices[:split])
        test_indices.extend(indices[split:])
    random.shuffle(train_indices); random.shuffle(test_indices)
    print(f"Train samples: {len(train_indices)}   Test samples: {len(test_indices)}")

    raw_train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.cache_batch, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=(device=="cuda"))
    raw_test_loader = DataLoader(Subset(dataset, test_indices), batch_size=args.cache_batch, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=(device=="cuda"))

    beats = load_beats(args.checkpoint, device=device)
    head = ClassifierHead(input_dim=args.embed_dim, hidden_dim=args.head_hidden, num_classes=args.num_classes).to(device)

    os.makedirs(args.output_dir, exist_ok=True)
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Option to cache features (recommended)
    use_cache = args.cache_features
    if use_cache:
        cache_path = os.path.join(args.output_dir, "cached_beats_feats.pt")
        if os.path.exists(cache_path):
            print("Loading cached embeddings:", cache_path)
            d = torch.load(cache_path, map_location="cpu")
            train_feats = d["train_feats"]; train_labels = d["train_labels"]
            test_feats = d["test_feats"]; test_labels = d["test_labels"]
        else:
            print("Extracting and caching train embeddings (one-time).")
            train_feats, train_labels = extract_and_cache_embeddings(beats, raw_train_loader, device, cache_path + ".train", None)
            test_feats, test_labels = extract_and_cache_embeddings(beats, raw_test_loader, device, cache_path + ".test", None)
            torch.save({"train_feats": train_feats, "train_labels": train_labels, "test_feats": test_feats, "test_labels": test_labels}, cache_path)

        train_dataset = torch.utils.data.TensorDataset(train_feats, train_labels)
        test_dataset = torch.utils.data.TensorDataset(test_feats, test_labels)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        val_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        for p in beats.parameters(): p.requires_grad = False
    else:
        train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        val_loader = DataLoader(Subset(dataset, test_indices), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        for p in beats.parameters(): p.requires_grad = False

    # Choose GradScaler API safely (newer torch has torch.amp.GradScaler)
    try:
        scaler = torch.amp.GradScaler(enabled=args.use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(head.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    total_steps = args.phase1_epochs * len(train_loader)
    scheduler = linear_warmup_cosine_scheduler(optimizer, warmup_steps=max(1, int(0.05 * total_steps)), total_steps=total_steps)

    # Histories for plotting
    train_losses_history = []
    val_losses_history = []
    val_acc_history = []

    best_val = float("inf"); no_improve = 0
    print("Phase 1: training classifier head...")
    for epoch in range(args.phase1_epochs):
        head.train()
        running_loss = 0.0; total = 0
        pbar = tqdm(train_loader, desc=f"Phase1 Epoch {epoch+1}/{args.phase1_epochs}")
        for batch in pbar:
            if use_cache:
                feats, labels = batch
                feats = feats.to(device); labels = labels.to(device)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=args.use_amp):
                    logits = head(feats)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip: torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()
            else:
                wav, labels = batch
                wav = wav.to(device); labels = labels.to(device)
                with torch.no_grad():
                    out = beats.extract_features(wav.squeeze(1))
                    feats = out[0] if isinstance(out, tuple) else out
                    pooled = feats.mean(dim=1)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=args.use_amp):
                    logits = head(pooled)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip: torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        scheduler.step()
        val_loss, val_acc, _, _ = evaluate(beats, head, val_loader, device, use_cache)
        train_loss_epoch = running_loss / max(1, total)
        train_losses_history.append(train_loss_epoch)
        val_losses_history.append(val_loss)
        val_acc_history.append(val_acc)

        print(f"Phase1 Epoch {epoch+1} | Train Loss: {train_loss_epoch:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        if val_loss < best_val - args.early_stop_delta:
            best_val = val_loss; no_improve = 0
            torch.save({"head": head.state_dict(), "beats": beats.state_dict(), "epoch": epoch+1}, os.path.join(args.output_dir, "best_phase1.pth"))
        else:
            no_improve += 1
            if no_improve >= args.early_stop_patience:
                print("Early stopping Phase1.")
                break

    # Phase 2: unfreeze last N layers
    print("Phase 2: unfreezing backbone and fine-tuning (last %d layers)..." % args.unfreeze_last_n)
    if hasattr(beats, "encoder") and hasattr(beats.encoder, "layers"):
        to_unfreeze = beats.encoder.layers[-args.unfreeze_last_n:]
        for layer in to_unfreeze:
            for p in layer.parameters():
                p.requires_grad = True
    else:
        print("Warning: could not find encoder.layers; unfreezing all backbone parameters")
        for p in beats.parameters():
            p.requires_grad = True

    backbone_params = [p for p in beats.parameters() if p.requires_grad]
    param_groups = [
        {"params": head.parameters(), "lr": args.lr_head},
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay}
    ]
    optimizer = optim.AdamW(param_groups, lr=args.lr_head, weight_decay=args.weight_decay)
    total_steps = args.phase2_epochs * len(train_loader)
    scheduler = linear_warmup_cosine_scheduler(optimizer, warmup_steps=max(1, int(0.05 * total_steps)), total_steps=total_steps)
    # reuse scaler (already defined)
    best_val = float("inf"); no_improve = 0

    for epoch in range(args.phase2_epochs):
        head.train(); beats.train()
        running_loss = 0.0; total = 0
        pbar = tqdm(train_loader, desc=f"Phase2 Epoch {epoch+1}/{args.phase2_epochs}")
        for batch in pbar:
            if use_cache:
                feats, labels = batch
                feats = feats.to(device); labels = labels.to(device)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=args.use_amp):
                    logits = head(feats)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip: torch.nn.utils.clip_grad_norm_(list(head.parameters()) + backbone_params, args.grad_clip)
                scaler.step(optimizer); scaler.update()
            else:
                wav, labels = batch
                wav = wav.to(device); labels = labels.to(device)
                out = beats.extract_features(wav.squeeze(1))
                feats = out[0] if isinstance(out, tuple) else out
                pooled = feats.mean(dim=1)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=args.use_amp):
                    logits = head(pooled)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip: torch.nn.utils.clip_grad_norm_(list(head.parameters()) + backbone_params, args.grad_clip)
                scaler.step(optimizer); scaler.update()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        scheduler.step()
        val_loss, val_acc, _, _ = evaluate(beats, head, val_loader, device, use_cache)
        train_loss_epoch = running_loss / max(1, total)
        train_losses_history.append(train_loss_epoch)
        val_losses_history.append(val_loss)
        val_acc_history.append(val_acc)

        print(f"Phase2 Epoch {epoch+1} | Train Loss: {train_loss_epoch:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        if val_loss < best_val - args.early_stop_delta:
            best_val = val_loss; no_improve = 0
            torch.save({"head": head.state_dict(), "beats": beats.state_dict(), "epoch": epoch+1}, os.path.join(args.output_dir, "best_phase2.pth"))
        else:
            no_improve += 1
            if no_improve >= args.early_stop_patience:
                print("Early stopping Phase2.")
                break

    # Final evaluation and plots
    val_loss, val_acc, all_preds, all_labels = evaluate(beats, head, val_loader, device, use_cache)
    print(f"Final | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    # PLOT: Loss curve
    plt.figure()
    plt.plot(train_losses_history, label="Train Loss")
    plt.plot(val_losses_history, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "loss_curve.png"))
    plt.close()

    # PLOT: Accuracy curve
    plt.figure()
    plt.plot(val_acc_history, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "accuracy_curve.png"))
    plt.close()

    # PLOT: Confusion matrix (use last evaluation preds/labels)
    if len(all_labels) > 0:
        cm = confusion_matrix(all_labels, all_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=dataset.classes)
        disp.plot(cmap="Blues")
        plt.title("Confusion Matrix")
        plt.savefig(os.path.join(plots_dir, "confusion_matrix.png"))
        plt.close()

    # Save final model
    torch.save({"head": head.state_dict(), "beats": beats.state_dict()}, os.path.join(args.output_dir, "final_model.pth"))
    print(f"Saved final model and plots to {args.output_dir}")

# -------------------------
# Argument parser
# -------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="./selected")
    p.add_argument("--checkpoint", type=str, default="BEATs_iter3_plus_AS2M (1).pt")
    p.add_argument("--output_dir", type=str, default="outputs")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--cache_batch", type=int, default=32)
    p.add_argument("--cache_features", action="store_true", help="Cache embeddings and train head only (recommended)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--phase1_epochs", type=int, default=5)
    p.add_argument("--phase2_epochs", type=int, default=10)
    p.add_argument("--train_per_class", type=int, default=3000)  # kept for backward compatibility but not used
    p.add_argument("--test_per_class", type=int, default=2000)   # kept for backward compatibility but not used
    p.add_argument("--embed_dim", type=int, default=768)
    p.add_argument("--head_hidden", type=int, default=512)
    p.add_argument("--num_classes", type=int, default=2)
    p.add_argument("--lr_head", type=float, default=3e-4)
    p.add_argument("--lr_backbone", type=float, default=7e-5)
    p.add_argument("--unfreeze_last_n", type=int, default=4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--use_amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early_stop_patience", type=int, default=3)
    p.add_argument("--early_stop_delta", type=float, default=1e-4)
    return p.parse_args()

if __name__ == "__main__":
    args = get_args()
    train_finetune(args)
