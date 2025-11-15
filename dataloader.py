


import os
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import random


class AudioDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.real_files = [os.path.join(root_dir, "real", f) for f in os.listdir(os.path.join(root_dir, "real"))]
        self.fake_files = [os.path.join(root_dir, "fake", f) for f in os.listdir(os.path.join(root_dir, "fake"))]
        self.files = [(f, 0) for f in self.real_files] + [(f, 1) for f in self.fake_files]
        random.shuffle(self.files)
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path, label = self.files[idx]
        waveform, sr = torchaudio.load(file_path)
        if self.transform:
            waveform = self.transform(waveform)
        return waveform, label

def get_dataloaders(root_dir, batch_size=8):
    dataset = AudioDataset(root_dir)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = torch.utils.data.random_split(dataset, [train_size, test_size])
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(test_set, batch_size=batch_size, shuffle=False),
    )
