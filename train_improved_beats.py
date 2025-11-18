#!/usr/bin/env python3
"""
train_improved_beats.py (optimized full script)

Improved BEATs fine-tuning pipeline:
 - SpecAugment (optional)
 - Temporal Attention pooling
 - Two-phase fine-tuning (head-only, then unfreeze last N layers)
 - Optional caching of embeddings for fast head training
 - Saves training/validation curves and final ROC/PR/confusion matrix

This version includes safe speed improvements:
 - cudnn benchmark/fastest enabled when CUDA is available
 - mixed precision enabled by default (use_amp True)
 - default num_workers increased for faster loading (adjust for Windows if issues)
 - SpecAugment is optional and disabled by default (because raw BEATs uses waveform)
"""

import os
import argparse
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchaudio

# Metrics & plotting
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt

# === Local BEATs implementation (must be present in project) ===
# from BEATs import BEATs, BEATsConfig
# The user's repo should contain BEATs.py exporting BEATs and BEATsConfig
try:
    from BEATs import BEATs, BEATsConfig
except Exception as e:
    raise ImportError("Could not import BEATs or BEATsConfig from BEATs.py. Ensure BEATs.py exists.") from e


# -------------------------
# Constants
# -------------------------
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MAX_SECONDS = 4
MAX_LEN = DEFAULT_SAMPLE_RATE * DEFAULT_MAX_SECONDS  # 64000


# -------------------------
# Dataset (class-balanced splitting by folder)
# -------------------------
class AudioDataset(Dataset):
    def __init__(self, root_dir, target_sr=DEFAULT_SAMPLE_RATE, limit_per_class=None):
        self.samples = []
        self.labels = []
        classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        if len(classes) == 0:
            raise ValueError(f"No class subfolders found in {root_dir}. Expected subfolders like 'real', 'fake'.")
        self.classes = classes
        for label, cls in enumerate(classes):
            folder = os.path.join(root_dir, cls)
            files = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]
            files = sorted(files)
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
        wav, sr = torchaudio.load(path)  # [channels, samples]
        # Convert to mono
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        # Resample if needed
        if sr != self.target_sr:
            wav = torchaudio.transforms.Resample(sr, self.target_sr)(wav)
        L = wav.size(1)
        if L < MAX_LEN:
            pad_len = MAX_LEN - L
            wav = torch.nn.functional.pad(wav, (0, pad_len))
        elif L > MAX_LEN:
            start = (L - MAX_LEN) // 2
            wav = wav[:, start:start + MAX_LEN]
        return wav, self.labels[idx]


# -------------------------
# SpecAugment (simple implementation)
# -------------------------
class SpecAugment:
    def __init__(self, time_mask_param=80, freq_mask_param=27, num_time_masks=1, num_freq_masks=1):
        self.time_mask_param = time_mask_param
        self.freq_mask_param = freq_mask_param
        self.num_time_masks = num_time_masks
        self.num_freq_masks = num_freq_masks
        # pre-create transformers to avoid recreating inside call
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=DEFAULT_SAMPLE_RATE, n_mels=128)
        self.amp2db = torchaudio.transforms.AmplitudeToDB()

    def __call__(self, waveform):
        # waveform: Tensor [1, samples]
        # Convert to mel, mask, but return waveform possibly with time-domain mask applied
        mel = self.mel(waveform)  # [1, n_mels, T]
        mel_db = self.amp2db(mel)
        _, F, T = mel_db.shape
        # freq masks
        for _ in range(self.num_freq_masks):
            f = random.randrange(0, min(self.freq_mask_param, F))
            f0 = random.randrange(0, max(1, F - f))
            mel_db[:, f0:f0+f, :] = 0.0
        # time masks
        last_t = 0
        for _ in range(self.num_time_masks):
            t = random.randrange(0, min(self.time_mask_param, T))
            t0 = random.randrange(0, max(1, T - t))
            mel_db[:, :, t0:t0+t] = 0.0
            last_t = t
        # Apply a conservative time-domain mask on waveform (optional)
        if last_t > 0:
            mask_len = int(min(waveform.shape[1], max(1, DEFAULT_SAMPLE_RATE * 0.1)))  # up to 0.1s
            start = random.randrange(0, waveform.shape[1] - mask_len + 1)
            waveform[:, start:start+mask_len] = 0.0
        return waveform


# -------------------------
# Temporal Attention Pooling
# -------------------------
class TemporalAttentionPooling(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.att = nn.Sequential(
            nn.Linear(in_dim, max(64, in_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(64, in_dim // 2), 1)
        )

    def forward(self, x):
        # x: [B, T, D]
        weights = self.att(x)  # [B, T, 1]
        weights = torch.softmax(weights.squeeze(-1), dim=-1)  # [B, T]
        out = torch.sum(x * weights.unsqueeze(-1), dim=1)  # [B, D]
        return out, weights


# -------------------------
# Classifier Head (small MLP)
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
# BEATs loader (re-usable helper)
# -------------------------
def load_beats(checkpoint_path="BEATs_iter3_plus_AS2M (1).pt", device="cpu", verbose=True):
    if verbose:
        print(f"🔹 Attempting to load BEATs checkpoint: {checkpoint_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg_dict = None
    for key in ("cfg", "config", "args", "beat_cfg", "model_cfg"):
        if key in ckpt:
            cfg_dict = ckpt[key]; break
    if cfg_dict is None:
        for candidate_key in ckpt.keys():
            candidate = ckpt[candidate_key]
            if isinstance(candidate, dict) and any(k in candidate for k in ("input_patch_size", "embed_dim", "encoder_layers", "encoder_embed_dim")):
                cfg_dict = candidate; break
    if cfg_dict is not None:
        if not isinstance(cfg_dict, dict):
            try:
                cfg_dict = vars(cfg_dict)
            except Exception:
                cfg_dict = getattr(cfg_dict, "__dict__", None) or dict(cfg_dict)
        cfg = BEATsConfig(cfg=cfg_dict)
    else:
        print("⚠️ WARNING: No config found in checkpoint. Using BEATsConfig() fallback.")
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
    return model, cfg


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


def extract_and_cache_embeddings(beats, loader, device, cache_file):
    beats.eval()
    feats_list = []
    labels_list = []
    with torch.no_grad():
        for wav, labels in tqdm(loader, desc=f"Caching BEATs features -> {cache_file}"):
            wav = wav.to(device)
            out = beats.extract_features(wav.squeeze(1))
            feats = out[0] if isinstance(out, tuple) else out
            pooled = feats.mean(dim=1).cpu()
            feats_list.append(pooled)
            labels_list.append(torch.tensor(labels))
    feats = torch.cat(feats_list, dim=0)
    labels = torch.cat(labels_list, dim=0).long()
    torch.save({"feats": feats, "labels": labels}, cache_file)
    return feats, labels


def evaluate_epoch(beats, head, loader, device, use_cache=False, attention_pool=None):
    head.eval()
    beats.eval()
    loss_fn = nn.CrossEntropyLoss()
    running_loss = 0.0; total = 0
    all_preds, all_labels, all_scores = [], [], []
    with torch.no_grad():
        for batch in loader:
            if use_cache:
                feats, labels = batch
                feats = feats.to(device); labels = labels.to(device)
                logits = head(feats)
            else:
                wav, labels = batch
                wav = wav.to(device); labels = labels.to(device)
                out = beats.extract_features(wav.squeeze(1))
                feats = out[0] if isinstance(out, tuple) else out  # [B, T, D]
                if attention_pool is not None:
                    pooled, _ = attention_pool(feats)
                else:
                    pooled = feats.mean(dim=1)
                logits = head(pooled)
            loss = loss_fn(logits, labels)
            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # prob of class 1 (assume fake)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_scores.extend(probs.tolist())
    avg_loss = running_loss / max(1, total)
    acc = 100.0 * (np.array(all_preds) == np.array(all_labels)).mean() if total>0 else 0.0
    return avg_loss, acc, all_preds, all_labels, all_scores


# -------------------------
# Main training function
# -------------------------
def train_finetune(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # Safe speed settings
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            # 'fastest' attribute may not exist in some PyTorch builds; guard it
            torch.backends.cudnn.fastest = True
        except Exception:
            pass

    # reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    # -----------------------------
    # Prepare dataset and balanced split 80/20 per class from selected/real and selected/fake
    # -----------------------------
    base_dir = args.data_dir
    dataset_all = AudioDataset(base_dir, limit_per_class=None)
    labels = dataset_all.labels
    idx_by_label = {}
    for i, l in enumerate(labels):
        idx_by_label.setdefault(l, []).append(i)
    for k in idx_by_label:
        random.shuffle(idx_by_label[k])

    train_indices, val_indices = [], []
    for label, indices in idx_by_label.items():
        cnt = len(indices)
        split = int(0.8 * cnt)
        train_indices.extend(indices[:split])
        val_indices.extend(indices[split:])
    random.shuffle(train_indices); random.shuffle(val_indices)
    print(f"Train samples: {len(train_indices)}   Val samples: {len(val_indices)}")

    # Create loaders (raw wavs)
    train_subset = Subset(dataset_all, train_indices)
    val_subset = Subset(dataset_all, val_indices)

    raw_train_loader = DataLoader(train_subset, batch_size=args.cache_batch, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=(device=="cuda"))
    raw_val_loader = DataLoader(val_subset, batch_size=args.cache_batch, shuffle=False,
                                num_workers=args.num_workers, pin_memory=(device=="cuda"))

    # -----------------------------
    # Load BEATs and attention pooling
    # -----------------------------
    beats, cfg = load_beats(args.checkpoint, device=device)
    # embed_dim override from cfg if provided
    embed_dim = getattr(cfg, "encoder_embed_dim", getattr(cfg, "embed_dim", args.embed_dim))
    attention_pool = TemporalAttentionPooling(in_dim=embed_dim).to(device) if args.use_attention else None

    # classifier head
    head = ClassifierHead(input_dim=embed_dim, hidden_dim=args.head_hidden, num_classes=args.num_classes).to(device)

    os.makedirs(args.output_dir, exist_ok=True)
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # SpecAugment instance (optional)
    specaug = SpecAugment() if args.use_specaugment else None

    # Optionally cache features
    use_cache = args.cache_features
    if use_cache:
        cache_path = os.path.join(args.output_dir, "cached_beats_feats.pt")
        if os.path.exists(cache_path):
            print("Loading cached embeddings:", cache_path)
            d = torch.load(cache_path, map_location="cpu")
            train_feats = d["train_feats"]; train_labels = d["train_labels"]
            val_feats = d["val_feats"]; val_labels = d["val_labels"]
        else:
            print("Extracting and caching train embeddings (one-time).")
            train_feats, train_labels = extract_and_cache_embeddings(beats, raw_train_loader, device, cache_path + ".train")
            val_feats, val_labels = extract_and_cache_embeddings(beats, raw_val_loader, device, cache_path + ".val")
            torch.save({"train_feats": train_feats, "train_labels": train_labels, "val_feats": val_feats, "val_labels": val_labels}, cache_path)
        train_dataset = torch.utils.data.TensorDataset(train_feats, train_labels)
        val_dataset = torch.utils.data.TensorDataset(val_feats, val_labels)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        # freeze backbone if training head in phase1
        for p in beats.parameters():
            p.requires_grad = False
    else:
        # end-to-end using raw wavs
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device=="cuda"))
        for p in beats.parameters():
            p.requires_grad = False

    # Use GradScaler for AMP
    try:
        scaler = torch.amp.GradScaler(enabled=args.use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    criterion = nn.CrossEntropyLoss()

    # -----------------------------
    # Phase 1: train head only
    # -----------------------------
    print("Phase 1: training classifier head...")
    optimizer = optim.AdamW(head.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    total_steps = args.phase1_epochs * max(1, len(train_loader))
    scheduler = linear_warmup_cosine_scheduler(optimizer, warmup_steps=max(1, int(0.05 * total_steps)), total_steps=total_steps)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": [], "val_ap": []}

    best_val_loss = float("inf"); no_improve = 0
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
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()
            else:
                wav, labels = batch
                wav = wav.to(device); labels = labels.to(device)
                # optional SpecAugment on waveform
                if specaug is not None:
                    wav = specaug(wav)
                with torch.no_grad():
                    out = beats.extract_features(wav.squeeze(1))
                    feats = out[0] if isinstance(out, tuple) else out
                    if attention_pool is not None:
                        pooled, _ = attention_pool(feats)
                    else:
                        pooled = feats.mean(dim=1)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=args.use_amp):
                    logits = head(pooled)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        scheduler.step()
        val_loss, val_acc, val_preds, val_labels, val_scores = evaluate_epoch(beats, head, val_loader, device, use_cache, attention_pool=attention_pool)
        epoch_train_loss = running_loss / max(1, total)
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # compute AUC / AP for val if enough samples
        try:
            fpr, tpr, _ = roc_curve(val_labels, val_scores)
            roc_auc = auc(fpr, tpr)
            avg_precision = average_precision_score(val_labels, val_scores)
        except Exception:
            roc_auc = 0.0; avg_precision = 0.0
        history["val_auc"].append(roc_auc)
        history["val_ap"].append(avg_precision)

        print(f"Phase1 Epoch {epoch+1} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val AUC: {roc_auc:.4f}")
        if val_loss < best_val_loss - args.early_stop_delta:
            best_val_loss = val_loss; no_improve = 0
            torch.save({"head": head.state_dict(), "beats": beats.state_dict(), "epoch": epoch+1}, os.path.join(args.output_dir, "best_phase1.pth"))
        else:
            no_improve += 1
            if no_improve >= args.early_stop_patience:
                print("Early stopping Phase1.")
                break

    # -----------------------------
    # Phase 2: unfreeze last N layers and fine-tune
    # -----------------------------
    print("Phase 2: unfreezing backbone and fine-tuning (last %d layers)..." % args.unfreeze_last_n)
    if hasattr(beats, "encoder") and hasattr(beats.encoder, "layers"):
        try:
            to_unfreeze = beats.encoder.layers[-args.unfreeze_last_n:]
            for layer in to_unfreeze:
                for p in layer.parameters(): p.requires_grad = True
        except Exception:
            for p in beats.parameters(): p.requires_grad = True
    else:
        print("Warning: encoder.layers not found, unfreezing all backbone parameters")
        for p in beats.parameters(): p.requires_grad = True

    backbone_params = [p for p in beats.parameters() if p.requires_grad]
    param_groups = [
        {"params": head.parameters(), "lr": args.lr_head},
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay}
    ]
    optimizer = optim.AdamW(param_groups, lr=args.lr_head, weight_decay=args.weight_decay)
    total_steps = args.phase2_epochs * max(1, len(train_loader))
    scheduler = linear_warmup_cosine_scheduler(optimizer, warmup_steps=max(1, int(0.05 * total_steps)), total_steps=total_steps)

    best_val_loss = float("inf"); no_improve = 0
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
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(list(head.parameters()) + backbone_params, args.grad_clip)
                scaler.step(optimizer); scaler.update()
            else:
                wav, labels = batch
                wav = wav.to(device); labels = labels.to(device)
                if specaug is not None:
                    wav = specaug(wav)
                out = beats.extract_features(wav.squeeze(1))
                feats = out[0] if isinstance(out, tuple) else out
                if attention_pool is not None:
                    pooled, _ = attention_pool(feats)
                else:
                    pooled = feats.mean(dim=1)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=args.use_amp):
                    logits = head(pooled)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(list(head.parameters()) + backbone_params, args.grad_clip)
                scaler.step(optimizer); scaler.update()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        scheduler.step()
        val_loss, val_acc, val_preds, val_labels, val_scores = evaluate_epoch(beats, head, val_loader, device, use_cache, attention_pool=attention_pool)
        epoch_train_loss = running_loss / max(1, total)
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        try:
            fpr, tpr, _ = roc_curve(val_labels, val_scores)
            roc_auc = auc(fpr, tpr)
            avg_precision = average_precision_score(val_labels, val_scores)
        except Exception:
            roc_auc = 0.0; avg_precision = 0.0
        history["val_auc"].append(roc_auc)
        history["val_ap"].append(avg_precision)

        print(f"Phase2 Epoch {epoch+1} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val AUC: {roc_auc:.4f}")
        if val_loss < best_val_loss - args.early_stop_delta:
            best_val_loss = val_loss; no_improve = 0
            torch.save({"head": head.state_dict(), "beats": beats.state_dict(), "epoch": epoch+1}, os.path.join(args.output_dir, "best_phase2.pth"))
        else:
            no_improve += 1
            if no_improve >= args.early_stop_patience:
                print("Early stopping Phase2.")
                break

    # -----------------------------
    # Final evaluation on validation and save final model + plots
    # -----------------------------
    val_loss, val_acc, val_preds, val_labels, val_scores = evaluate_epoch(beats, head, val_loader, device, use_cache, attention_pool=attention_pool)
    print(f"Final Val | Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%")
    torch.save({"head": head.state_dict(), "beats": beats.state_dict()}, os.path.join(args.output_dir, "final_model.pth"))

    # Save training curves
    epochs_range = list(range(1, len(history["train_loss"]) + 1))
    plt.figure()
    plt.plot(epochs_range, history["train_loss"], label="Train Loss")
    plt.plot(epochs_range, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs_range, history["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "accuracy_curve.png"))
    plt.close()

    # Confusion matrix & classification report on validation
    cm = confusion_matrix(val_labels, val_preds)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    tick_marks = np.arange(len(dataset_all.classes))
    plt.xticks(tick_marks, dataset_all.classes, rotation=45)
    plt.yticks(tick_marks, dataset_all.classes)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title("Validation Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'), ha='center', va='center')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "val_confusion_matrix.png"))
    plt.close()

    print("\nClassification report (validation):")
    try:
        print(classification_report(val_labels, val_preds, target_names=dataset_all.classes, zero_division=0))
    except Exception as e:
        print("Could not print classification report (validation):", e)

    # ROC & PR on validation
    try:
        fpr, tpr, _ = roc_curve(val_labels, val_scores)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("Validation ROC Curve"); plt.legend()
        plt.savefig(os.path.join(plots_dir, "val_roc_curve.png"))
        plt.close()

        precision, recall, _ = precision_recall_curve(val_labels, val_scores)
        ap = average_precision_score(val_labels, val_scores)
        plt.figure()
        plt.plot(recall, precision, label=f"AP = {ap:.4f}")
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title("Validation Precision-Recall Curve"); plt.legend()
        plt.savefig(os.path.join(plots_dir, "val_pr_curve.png"))
        plt.close()
    except Exception as e:
        print("Could not compute ROC/PR on validation:", e)

    print(f"Saved plots to {plots_dir}")
    print("Training complete.")


# -------------------------
# CLI args
# -------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="./selected", help="Root directory with class subfolders (e.g., ./selected)")
    p.add_argument("--checkpoint", type=str, default="BEATs_iter3_plus_AS2M (1).pt", help="Path to BEATs checkpoint")
    p.add_argument("--output_dir", type=str, default="outputs", help="Directory to save models and plots")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--cache_batch", type=int, default=32)
    p.add_argument("--cache_features", action="store_true", help="Extract and cache BEATs embeddings for faster head training")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader num_workers (set 0 on some Windows installs if issues)")
    p.add_argument("--phase1_epochs", type=int, default=5)
    p.add_argument("--phase2_epochs", type=int, default=10)
    p.add_argument("--embed_dim", type=int, default=768)
    p.add_argument("--head_hidden", type=int, default=512)
    p.add_argument("--num_classes", type=int, default=2)
    p.add_argument("--lr_head", type=float, default=3e-4)
    p.add_argument("--lr_backbone", type=float, default=7e-5)
    p.add_argument("--unfreeze_last_n", type=int, default=3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--use_amp", action="store_true", default=True, help="Enable mixed precision (recommended)")
    p.add_argument("--use_attention", action="store_true", default=True, help="Enable temporal attention pooling (recommended)")
    p.add_argument("--use_specaugment", action="store_true", default=False, help="Enable SpecAugment augmentation (disabled by default for speed)")
    p.add_argument("--cache_features_force", action="store_true", help="Force re-generate cached features")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early_stop_patience", type=int, default=3)
    p.add_argument("--early_stop_delta", type=float, default=1e-4)
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    # Print configuration summary
    print("Configuration:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    train_finetune(args)
