import torch
import torchaudio
from model_inference import BEATsInference

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the TRAINED MODEL
model = BEATsInference(
    checkpoint_beats="BEATs_iter3_plus_AS2M (1).pt",
    checkpoint_final="outputs/final_model.pth",
    device=device
).to(device)

model.eval()

def predict(path):
    wav, sr = torchaudio.load(path)
    wav = wav.to(device)

    logits = model(wav, sr)
    probs = torch.softmax(logits, dim=1)
    pred = torch.argmax(probs).item()
    classes = ["REAL", "FAKE"]

    print("\n=== RESULT ===")
    print("File:", path)
    print("Prediction:", classes[pred])
    print(f"REAL={probs[0,0]:.4f}  FAKE={probs[0,1]:.4f}")
    return pred, probs

# CHANGE THIS TO YOUR TEST FILE
predict("sample.wav")
