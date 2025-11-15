# plot_roc.py
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, RocCurveDisplay, precision_recall_curve, average_precision_score

# If you want to run raw model path, import your BEATs loader:
# from BEATs import BEATs, BEATsConfig
# and also load classifier head if separate.

# -------------------------
# CONFIG
# -------------------------
CACHE_PATH = "cached_beats_feats.pt"   # change if your cache file different
OUT_DIR = "outputs/plots"
os.makedirs(OUT_DIR, exist_ok=True)

USE_CACHE_IF_AVAILABLE = True   # prefer cached embeddings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
POS_LABEL = 1  # which label is 'positive' (real or fake depending on your label mapping)

# -------------------------
# HELPERS
# -------------------------
def load_cached_embeddings(cache_path):
    d = torch.load(cache_path, map_location="cpu")
    # Accept common key names
    if "test_feats" in d and "test_labels" in d:
        feats = d["test_feats"]    # tensor [N, D]
        labels = d["test_labels"]  # tensor [N]
        return feats, labels
    # alternate keys
    if "feats" in d and "labels" in d:
        return d["feats"], d["labels"]
    # fallback: try train/test combined layout
    for k in d:
        # search for keys containing 'test' heuristically
        if "test" in k and isinstance(d[k], torch.Tensor):
            # risky heuristic; prefer explicit keys above
            pass
    raise ValueError(f"Cache file {cache_path} does not contain recognized keys ('test_feats','test_labels').")

# If you want predictions from raw model, implement this function:
def compute_probs_from_model(beats, head, dataloader, device):
    """
    beats: the BEATs backbone (in eval mode)
    head: classifier head (nn.Module) returning logits for two classes OR single logit
    dataloader: yields (wav, labels) batches
    Returns: probs (N,) for positive class, labels (N,)
    """
    beats.eval(); head.eval()
    all_probs = []
    all_labels = []
    softmax = torch.nn.Softmax(dim=1)
    with torch.no_grad():
        for wav, labels in dataloader:
            wav = wav.to(device)
            labels = labels.to(device)
            out = beats.extract_features(wav.squeeze(1))   # your extract_features may return (feats, mask)
            feats = out[0] if isinstance(out, tuple) else out
            pooled = feats.mean(dim=1)  # [B, embed_dim]
            logits = head(pooled)       # [B, num_classes] or [B,]
            if logits.dim() == 1 or logits.size(1) == 1:
                # single logit (sigmoid)
                probs = torch.sigmoid(logits.view(-1))
            else:
                probs = softmax(logits)[:, POS_LABEL]
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return all_probs, all_labels

# -------------------------
# MAIN: try cache first, else show instructions to compute from model
# -------------------------
def main():
    if USE_CACHE_IF_AVAILABLE and os.path.exists(CACHE_PATH):
        print("Using cached embeddings:", CACHE_PATH)
        feats, labels = load_cached_embeddings(CACHE_PATH)  # tensors on CPU
        # If cache stores features and labels already split into train/test, we use test.
        # Our cache uses test_feats/test_labels — load_cached_embeddings returns those.
        # Convert to numpy:
        X = feats.numpy()
        y = labels.numpy()
        # If cache only contains embeddings, we need a classifier head to get probs.
        # Check whether cache contains probabilities already:
        if X.ndim == 1 or X.shape[1] == 1:
            raise ValueError("Cached features look like scalar probabilities; expected embedding vectors.")
        # Option A: if cache contains logits/probs instead of embeddings, handle separately.
        # Here we assume cache contains embeddings -> we must either:
        #  1) load a saved head and compute probs from head (recommended), or
        #  2) if cache included saved probs, use them directly.
        # We'll try to detect saved probs:
        if "test_probs" in torch.load(CACHE_PATH, map_location="cpu"):
            d = torch.load(CACHE_PATH, map_location="cpu")
            probs = d["test_probs"].numpy()
            y = d["test_labels"].numpy()
            print("Using stored test_probs from cache.")
        else:
            # FALLBACK: many pipelines saved pooled embeddings in cache; attempt to classify using a saved head
            # Try to load 'outputs/final_model.pth' if exists and contains 'head'
            model_path = "outputs/final_model.pth"
            if os.path.exists(model_path):
                print("Found candidate model head at", model_path, "-> attempting to load head and compute probs.")
                ck = torch.load(model_path, map_location="cpu")
                # try to get 'head' keys; user must have the head architecture file (ClassifierHead)
                # We'll attempt a simple linear head inference if saved.
                # IMPORTANT: you must have the ClassifierHead class definition in scope to load state_dict.
                from train import ClassifierHead  # <- ensure this import path matches your codebase
                head = ClassifierHead(input_dim=X.shape[1])
                head.load_state_dict(ck["head"])
                head = head.to(DEVICE).eval()
                # compute probs by batching embeddings
                batch = 256
                probs_list = []
                with torch.no_grad():
                    for i in range(0, X.shape[0], batch):
                        b = torch.from_numpy(X[i:i+batch]).to(DEVICE).float()
                        logits = head(b)
                        if logits.dim() == 1 or logits.size(1) == 1:
                            p = torch.sigmoid(logits.view(-1)).cpu().numpy()
                        else:
                            p = torch.nn.functional.softmax(logits, dim=1)[:, POS_LABEL].cpu().numpy()
                        probs_list.append(p)
                probs = np.concatenate(probs_list, axis=0)
            else:
                raise FileNotFoundError(
                    "Cache contains embeddings but no head found. Save classifier head or set up model inference. "
                    "Alternatively, re-run extraction storing probabilities or use the model forward path."
                )

    else:
        # No cache. Tell user how to run from model (because running here without model & head is impossible).
        raise FileNotFoundError(
            f"No cache found at {CACHE_PATH}. To compute ROC without cache you must:\n"
            " - Load BEATs backbone and classifier head (your code),\n"
            " - Build a DataLoader for your validation/test set,\n"
            " - Use compute_probs_from_model(beats, head, dataloader, device) to get probs and labels.\n"
        )

    # -------------------------
    # Compute ROC & AUC
    # -------------------------
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

    fpr, tpr, thresholds = roc_curve(y, probs, pos_label=POS_LABEL)
    roc_auc = auc(fpr, tpr)
    ap = average_precision_score(y, probs)  # area under PR curve

    print(f"AUC (ROC): {roc_auc:.4f}")
    print(f"Average precision (AP): {ap:.4f}")

    # -------------------------
    # Plot ROC
    # -------------------------
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="chance")
    # mark example thresholds (choose 5 evenly spaced thresholds)
    n_mark = 5
    idxs = np.linspace(0, len(thresholds) - 1, n_mark, dtype=int)
    for i in idxs:
        th = thresholds[i]
        plt.scatter(fpr[i], tpr[i], s=40, label=f"thr={th:.3f}")
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    out_path = os.path.join(OUT_DIR, "roc_curve.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved ROC plot to", out_path)

    # -------------------------
    # Also save PR curve
    # -------------------------
    precision, recall, pr_thresholds = precision_recall_curve(y, probs, pos_label=POS_LABEL)
    ap = average_precision_score(y, probs)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(True)
    out_pr = os.path.join(OUT_DIR, "pr_curve.png")
    plt.savefig(out_pr, dpi=300)
    plt.close()
    print("Saved PR plot to", out_pr)

if __name__ == "__main__":
    main()
