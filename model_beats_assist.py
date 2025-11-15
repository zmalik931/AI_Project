import torch
import torch.nn as nn
import torchaudio
from BEATs import BEATs, BEATsConfig

class BEATSClassifier(nn.Module):
    def __init__(self, checkpoint_path="BEATs_iter3_plus_AS2M (1).pt"):
        super().__init__()

        print(f"🔹 Loading BEATs pretrained model from: {checkpoint_path}")

        # Load pretrained checkpoint
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # ✅ Create BEATsConfig and manually set required fields
        cfg = BEATsConfig()
        cfg.input_patch_size = 16       # essential for patch embedding
        cfg.embed_dim = 512
        cfg.encoder_layers = 12
        cfg.encoder_embed_dim = 768
        cfg.encoder_ffn_embed_dim = 3072
        cfg.encoder_attention_heads = 12
        cfg.activation_fn = "gelu"
        cfg.dropout = 0.1
        cfg.attention_dropout = 0.1
        cfg.activation_dropout = 0.0
        cfg.predictor_dropout = 0.1
        cfg.predictor_class = 527
        cfg.finetuned_model = False

        # ✅ Initialize BEATs model
        self.beats = BEATs(cfg)

        # Load the pretrained weights from checkpoint
        state_dict = checkpoint.get("model", checkpoint)
        self.beats.load_state_dict(state_dict, strict=False)
        self.beats.eval()

        # ✅ Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(cfg.encoder_embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, waveform, sampling_rate=16000):
        # 🔧 Fix 1: Ensure waveform shape is correct
        # Expected shape: [batch_size, num_samples]
        if waveform.ndim == 3 and waveform.size(1) == 1:
            waveform = waveform.squeeze(1)

        # 🔧 Fix 2: Resample to 16kHz if needed
        if sampling_rate != 16000:
            waveform = torchaudio.transforms.Resample(sampling_rate, 16000)(waveform)

        # ✅ Extract features from BEATs
        with torch.no_grad():
            print(f"🔍 Waveform shape before BEATs: {waveform.shape}")  # Debug check
            features, _ = self.beats.extract_features(waveform)
            features = features.mean(dim=1)  # Global average pooling

        logits = self.classifier(features)
        return logits
