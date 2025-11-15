import torch
import torchaudio
from model_beats_assist import BEATSClassifier  # <-- make sure this class exists in your project

# ----------------------------
# 1. Load and prepare the audio
# ----------------------------
audio_path = "sample.wav"  # 🔹 path to your test audio file
waveform, sr = torchaudio.load(audio_path)

# Resample to 16kHz if necessary
if sr != 16000:
    waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)

# Add a batch dimension: [1, channels, samples]
if waveform.dim() == 1:
    waveform = waveform.unsqueeze(0)

# ----------------------------
# 2. Load your trained model
# ----------------------------
# Initialize your model architecture
model = BEATSClassifier()

# Load trained weights
model.load_state_dict(torch.load("classifier.pt", map_location="cpu"))
model.eval()

# ----------------------------
# 3. Run inference
# ----------------------------
with torch.no_grad():
    outputs = model(waveform)   # forward pass
    probs = torch.nn.functional.softmax(outputs, dim=-1)
    predicted_label = torch.argmax(probs, dim=-1).item()

# ----------------------------
# 4. Display the results
# ----------------------------
print(f"Predicted label index: {predicted_label}")
print("Probabilities:", probs)

