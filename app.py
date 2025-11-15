# app.py
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np

# Page config
st.set_page_config(page_title="Deepfake Audio Detector", page_icon="🎵", layout="wide")

# -------------------------
# Hero Section
# -------------------------
st.markdown("""
<div style="background-color:#1f2937;padding:30px;border-radius:10px">
    <h1 style="color:white;text-align:center;">🎵 Environmental Sound Deepfake Detection</h1>
    <p style="color:white;text-align:center;font-size:18px;">
        Upload any audio clip and detect if it is REAL or FAKE. 
        View waveform, spectrogram, and prediction confidence.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# -------------------------
# Upload Section
# -------------------------
st.markdown("## Upload Audio File")
uploaded_file = st.file_uploader("", type=["wav"])

if uploaded_file:
    y, sr = librosa.load(uploaded_file, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)
    
    st.markdown(f"**Duration:** {duration:.2f}s")

    # -------------------------
    # Waveform and Spectrogram in columns
    # -------------------------
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Waveform")
        fig, ax = plt.subplots(figsize=(6,3))
        librosa.display.waveshow(y, sr=sr, ax=ax)
        ax.set_title("Waveform", color="black")
        st.pyplot(fig)

    with col2:
        st.markdown("### Mel Spectrogram")
        fig2, ax2 = plt.subplots(figsize=(6,3))
        spec = librosa.feature.melspectrogram(y=y, sr=sr)
        librosa.display.specshow(librosa.power_to_db(spec, ref=np.max),
                                 sr=sr, x_axis='time', y_axis='mel', ax=ax2)
        ax2.set_title("Mel Spectrogram", color="black")
        st.pyplot(fig2)
    
    # -------------------------
    # Dummy Prediction (replace with your model later)
    # -------------------------
    st.markdown("### Prediction")
    # Fancy colored card
    pred = "REAL"  # replace with your model
    confidence = 0.87
    color = "#16a34a" if pred=="REAL" else "#dc2626"

    st.markdown(f"""
    <div style='background-color:{color};padding:20px;border-radius:15px'>
        <h2 style='color:white;text-align:center'>{pred}</h2>
        <p style='color:white;text-align:center'>Confidence: {confidence*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)
# app.py
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np

# Page config
st.set_page_config(page_title="Deepfake Audio Detector", page_icon="🎵", layout="wide")

# -------------------------
# Hero Section
# -------------------------
st.markdown("""
<div style="background-color:#1f2937;padding:30px;border-radius:10px">
    <h1 style="color:white;text-align:center;">🎵 Environmental Sound Deepfake Detection</h1>
    <p style="color:white;text-align:center;font-size:18px;">
        Upload any audio clip and detect if it is REAL or FAKE. 
        View waveform, spectrogram, and prediction confidence.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# -------------------------
# Upload Section
# -------------------------
st.markdown("## Upload Audio File")
uploaded_file = st.file_uploader("", type=["wav"])

if uploaded_file:
    y, sr = librosa.load(uploaded_file, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)
    
    st.markdown(f"**Duration:** {duration:.2f}s")

    # -------------------------
    # Waveform and Spectrogram in columns
    # -------------------------
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Waveform")
        fig, ax = plt.subplots(figsize=(6,3))
        librosa.display.waveshow(y, sr=sr, ax=ax)
        ax.set_title("Waveform", color="black")
        st.pyplot(fig)

    with col2:
        st.markdown("### Mel Spectrogram")
        fig2, ax2 = plt.subplots(figsize=(6,3))
        spec = librosa.feature.melspectrogram(y=y, sr=sr)
        librosa.display.specshow(librosa.power_to_db(spec, ref=np.max),
                                 sr=sr, x_axis='time', y_axis='mel', ax=ax2)
        ax2.set_title("Mel Spectrogram", color="black")
        st.pyplot(fig2)
    
    # -------------------------
    # Dummy Prediction (replace with your model later)
    # -------------------------
    st.markdown("### Prediction")
    # Fancy colored card
    pred = "REAL"  # replace with your model
    confidence = 0.87
    color = "#16a34a" if pred=="REAL" else "#dc2626"

    st.markdown(f"""
    <div style='background-color:{color};padding:20px;border-radius:15px'>
        <h2 style='color:white;text-align:center'>{pred}</h2>
        <p style='color:white;text-align:center'>Confidence: {confidence*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)
