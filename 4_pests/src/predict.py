import torch
import torchaudio
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import Config
from models import CNN1D, TransformerModel
from dataset import VAIDDataset  # для функций предобработки

def load_model(model_path, config):
    if config.model_type == 'cnn1d':
        model = CNN1D(
            input_channels=1,
            num_classes=config.num_classes,
            channels=config.cnn_channels,
            kernel_size=config.kernel_size,
            dropout=config.dropout_cnn
        )
    else:
        model = TransformerModel(
            input_size=1,
            d_model=config.transformer_d_model,
            nhead=config.transformer_nhead,
            num_layers=config.transformer_num_layers,
            dim_feedforward=config.transformer_dim_feedforward,
            dropout=config.dropout_transformer,
            num_classes=config.num_classes,
            max_len=config.max_seq_len
        )
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model

def preprocess_audio(file_path, config):
    # Аналогично тому, как это делается в VAIDDataset, но без метки
    waveform, sr = torchaudio.load(file_path)
    if sr != config.sample_rate:
        resampler = torchaudio.transforms.Resample(sr, config.sample_rate)
        waveform = resampler(waveform)
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    target_length = int(config.sample_rate * config.duration)
    current_len = waveform.shape[1]
    if current_len > target_length:
        start = (current_len - target_length) // 2
        waveform = waveform[:, start:start + target_length]
    elif current_len < target_length:
        pad = target_length - current_len
        waveform = torch.nn.functional.pad(waveform, (0, pad))

    if config.use_spectrogram:
        spec_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_mels=config.n_mels,
            n_fft=1024,
            hop_length=256
        )
        spec = spec_transform(waveform)
        spec = torchaudio.transforms.AmplitudeToDB()(spec)
        spec = spec.unsqueeze(0)  # (1, n_mels, time)
        return spec.unsqueeze(0)  # добавим batch размер
    else:
        return waveform.unsqueeze(0)  # (1, 1, time)

def predict(file_path, config, model_path=None):
    if model_path is None:
        model_path = config.model_save_path
    model = load_model(model_path, config).to(config.device)
    input_tensor = preprocess_audio(file_path, config).to(config.device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()

    class_names = ['no_pest', 'pest']
    print(f"Predicted: {class_names[pred_class]} (confidence: {confidence:.4f})")
    return pred_class, confidence

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True, help='Path to audio file')
    args = parser.parse_args()
    config = Config()
    predict(args.file, config)