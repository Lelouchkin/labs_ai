import torch
import torch.nn as nn
import math

class CNN1D(nn.Module):
    def __init__(self, input_channels=1, num_classes=2, channels=[16,32,64,128], kernel_size=7, dropout=0.3):
        super().__init__()
        layers = []
        in_ch = input_channels
        for out_ch in channels:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(dropout)
            ])
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        # x: (batch, 1, time)
        x = self.conv(x)          # (batch, channels[-1], reduced_time)
        x = self.global_pool(x)   # (batch, channels[-1], 1)
        x = x.squeeze(-1)         # (batch, channels[-1])
        x = self.fc(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):
    def __init__(self, input_size=1, d_model=128, nhead=8, num_layers=4, dim_feedforward=256,
                 dropout=0.3, num_classes=2, max_len=1000):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                    dim_feedforward=dim_feedforward,
                                                    dropout=dropout, activation='relu',
                                                    batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (batch, 1, time) -> (batch, time, 1)
        x = x.transpose(1, 2)   # (batch, time, 1)
        x = self.input_proj(x)   # (batch, time, d_model)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)   # (batch, time, d_model)
        # Используем среднее по времени для классификации
        x = x.mean(dim=1)        # (batch, d_model)
        x = self.classifier(x)
        return x