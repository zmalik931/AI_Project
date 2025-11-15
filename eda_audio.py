# ESSD Audio-Only EDA - Real vs Fake
import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
import soundfile as sf

# ------------------------------
# 1. Paths
# ------------------------------
AUDIO_DIR_REAL = "selected/real/"
AUDIO_DIR_FAKE = "selected/fake/"
OUTPUT_DIR = "plots/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXAMPLE_FILE = "42953-9-0-16.wav"

# ------------------------------
# 2. Helper Functions
# ------------------------------
def load_audio(file_path):
    y, sr = librosa.load(file_path, sr=None)
    return y, sr

def snr(y):
    signal_power = np.mean(y**2)
    noise_power = np.var(y)
    return 10 * np.log10(signal_power / noise_power)

def rms(y):
    return np.sqrt(np.mean(y**2))

def peak_amplitude(y):
    return np.max(np.abs(y))

def plot_waveform(y, sr, title, filename):
    plt.figure(figsize=(12,4))
    librosa.display.waveshow(y, sr=sr)
    plt.title(title)
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()

def plot_spectrogram(y, sr, title, filename):
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    plt.figure(figsize=(12,4))
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()

def plot_mfcc(y, sr, title, filename):
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    plt.figure(figsize=(10,4))
    librosa.display.specshow(mfccs, x_axis='time')
    plt.colorbar()
    plt.title(title)
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()

# ------------------------------
# 3. One-to-One Comparison (Example File)
# ------------------------------
y_real, sr_real = load_audio(os.path.join(AUDIO_DIR_REAL, EXAMPLE_FILE))
y_fake, sr_fake = load_audio(os.path.join(AUDIO_DIR_FAKE, EXAMPLE_FILE))

# Waveform
plot_waveform(y_real, sr_real, "Waveform - Real Audio", "waveform_real_example.pdf")
plot_waveform(y_fake, sr_fake, "Waveform - Fake Audio", "waveform_fake_example.pdf")

# Spectrogram
plot_spectrogram(y_real, sr_real, "Spectrogram - Real Audio", "spectrogram_real_example.pdf")
plot_spectrogram(y_fake, sr_fake, "Spectrogram - Fake Audio", "spectrogram_fake_example.pdf")

# MFCC
plot_mfcc(y_real, sr_real, "MFCC - Real Audio", "mfcc_real_example.pdf")
plot_mfcc(y_fake, sr_fake, "MFCC - Fake Audio", "mfcc_fake_example.pdf")

# Stats comparison
example_stats = pd.DataFrame({
    'Type': ['Real', 'Fake'],
    'Duration': [len(y_real)/sr_real, len(y_fake)/sr_fake],
    'SNR (dB)': [snr(y_real), snr(y_fake)],
    'RMS': [rms(y_real), rms(y_fake)],
    'Peak': [peak_amplitude(y_real), peak_amplitude(y_fake)],
    'Skew': [skew(y_real), skew(y_fake)],
    'Kurtosis': [kurtosis(y_real), kurtosis(y_fake)]
})
example_stats.to_csv(os.path.join(OUTPUT_DIR, "example_file_stats.csv"), index=False)

# Bar plots for comparison
for col in ['Duration', 'SNR (dB)', 'RMS', 'Peak']:
    plt.figure(figsize=(6,4))
    sns.barplot(x='Type', y=col, data=example_stats)
    plt.title(f"{col} - Real vs Fake ({EXAMPLE_FILE})")
    plt.savefig(os.path.join(OUTPUT_DIR, f"{col.lower().replace(' ','_')}_example.pdf"))
    plt.close()

# ------------------------------
# 4. General Dataset Analysis (All Files)
# ------------------------------
def analyze_dataset(audio_dir, label):
    durations, snrs, rms_vals, peaks = [], [], [], []
    spectral_centroids, spectral_bandwidths, spectral_rolloff, zcr_vals = [], [], [], []
    
    files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]
    
    for f in files:
        y, sr = load_audio(os.path.join(audio_dir, f))
        durations.append(len(y)/sr)
        snrs.append(snr(y))
        rms_vals.append(rms(y))
        peaks.append(peak_amplitude(y))
        
        spectral_centroids.append(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        spectral_bandwidths.append(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        spectral_rolloff.append(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
        zcr_vals.append(np.mean(librosa.feature.zero_crossing_rate(y)))
    
    df = pd.DataFrame({
        'Type': label,
        'Duration': durations,
        'SNR': snrs,
        'RMS': rms_vals,
        'Peak': peaks,
        'Spectral_Centroid': spectral_centroids,
        'Spectral_Bandwidth': spectral_bandwidths,
        'Spectral_Rolloff': spectral_rolloff,
        'ZCR': zcr_vals
    })
    return df

df_real = analyze_dataset(AUDIO_DIR_REAL, 'Real')
df_fake = analyze_dataset(AUDIO_DIR_FAKE, 'Fake')
df_all = pd.concat([df_real, df_fake])

# Histograms for general dataset
features = ['Duration', 'SNR', 'RMS', 'Peak', 'Spectral_Centroid', 
            'Spectral_Bandwidth', 'Spectral_Rolloff', 'ZCR']

for feature in features:
    plt.figure(figsize=(8,5))
    sns.histplot(df_all, x=feature, hue='Type', bins=30, kde=True)
    plt.title(f"{feature} Distribution - Real vs Fake")
    plt.savefig(os.path.join(OUTPUT_DIR, f"{feature.lower()}_histogram_all.pdf"))
    plt.close()

# Label distribution (if labels exist)
if 'label' in df_all.columns:
    plt.figure(figsize=(10,5))
    sns.countplot(data=df_all, x='label', hue='Type')
    plt.title("Label Distribution - Real vs Fake")
    plt.savefig(os.path.join(OUTPUT_DIR, "label_distribution.pdf"))
    plt.close()

# Save full dataset stats
df_all.to_csv(os.path.join(OUTPUT_DIR, "all_dataset_stats.csv"), index=False)

print("✅ ESSD Audio-Only EDA Complete. All plots saved in 'plots/' folder.")
