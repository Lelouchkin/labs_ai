import os
import torch
import torchaudio
import soundfile as sf
import numpy as np
from torch.utils.data import Dataset
from config import Config

class VAIDDataset(Dataset):
    def __init__(self, file_paths, labels, config: Config, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.config = config
        self.transform = transform
        self.target_length = int(config.sample_rate * config.duration)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]

        # Загрузка аудио через soundfile (не требует FFmpeg)
        data, sr = sf.read(path)
        
        # Приведение к моно, если стерео
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
        
        waveform = torch.from_numpy(data).float().unsqueeze(0)  # (1, samples)

        # Ресемплинг, если нужно
        if sr != self.config.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.config.sample_rate)
            waveform = resampler(waveform)

        # Обрезка / дополнение до фиксированной длины
        current_len = waveform.shape[1]
        if current_len > self.target_length:
            start = np.random.randint(0, current_len - self.target_length)
            waveform = waveform[:, start:start + self.target_length]
        elif current_len < self.target_length:
            pad = self.target_length - current_len
            waveform = torch.nn.functional.pad(waveform, (0, pad))

        # Если нужно преобразовать в спектрограмму
        if self.config.use_spectrogram:
            spec_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.config.sample_rate,
                n_mels=self.config.n_mels,
                n_fft=1024,
                hop_length=256
            )
            spec = spec_transform(waveform)          # (1, n_mels, time)
            spec = torchaudio.transforms.AmplitudeToDB()(spec)
            return spec, label
        else:
            # raw сигнал
            return waveform, label