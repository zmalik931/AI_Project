import os, torchaudio

base_dir = "selected"  # try adjusting if needed
print("🔍 Scanning folder:", os.path.abspath(base_dir))
min_samples = 400

for root, _, files in os.walk(base_dir):
    for f in files:
        if f.endswith(".wav"):
            path = os.path.join(root, f)
            print("📂 Checking:", path)  # 👈 add this line
            try:
                waveform, sr = torchaudio.load(path)
                if waveform.shape[1] < min_samples:
                    print(f"⚠️ Too short ({waveform.shape[1]} samples): {path}")
            except Exception as e:
                print(f"❌ Error reading {path}: {e}")
