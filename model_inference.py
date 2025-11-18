import torch
import torchaudio
import torch.nn.functional as F

from BEATs import BEATs, BEATsConfig
from train import ClassifierHead, load_beats

TARGET_SR = 16000
FIXED_LEN = TARGET_SR * 4   # 4 seconds exactly

def preprocess_audio(path):
    wav, sr = torchaudio.load(path)

    # Convert to mono
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # Resample to 16 kHz
    if sr != TARGET_SR:
        wav = torchaudio.transforms.Resample(sr, TARGET_SR)(wav)

    L = wav.size(1)
    if L < FIXED_LEN:
        wav = F.pad(wav, (0, FIXED_LEN - L))
    else:
        start = (L - FIXED_LEN) // 2
        wav = wav[:, start:start + FIXED_LEN]

    return wav.unsqueeze(0)  # [1,1,64000]

def load_full_model(device):
    beats = load_beats("BEATs_iter3_plus_AS2M (1).pt", device=device)
    head = ClassifierHead(input_dim=768, hidden_dim=512, num_classes=2).to(device)

    ckpt = torch.load("outputs/final_model.pth", map_location=device)
    beats.load_state_dict(ckpt["beats"], strict=False)
    head.load_state_dict(ckpt["head"], strict=False)

    beats.eval(); head.eval()
    return beats, head

@torch.no_grad()
def infer(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    beats, head = load_full_model(device)
    wav = preprocess_audio(path).to(device)

    feats, _ = beats.extract_features(wav.squeeze(1))
    pooled = feats.mean(dim=1)
    logits = head(pooled)
    probs = torch.softmax(logits, dim=-1)[0]

    return {
        "predicted_class": torch.argmax(probs).item(),
        "real_probability": float(probs[0]),
        "fake_probability": float(probs[1])
    }

if __name__ == "__main__":
    out = infer("test.wav")
    print(out)
