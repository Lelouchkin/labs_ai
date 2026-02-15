import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Добавляем путь к src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from dataset import VAIDDataset
from models import CNN1D, TransformerModel
from utils import calculate_metrics, plot_confusion_matrix, plot_roc_curve, plot_training_curves, EarlyStopping

def get_file_paths_and_labels(data_dir):
    """Собирает все пути к аудиофайлам и метки из подпапок pest / no_pest."""
    paths, labels = [], []
    classes = {'pest': 1, 'no_pest': 0}
    for class_name, label in classes.items():
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.endswith(('.wav', '.mp3', '.flac')):
                paths.append(os.path.join(class_dir, fname))
                labels.append(label)
    return paths, labels

def create_model(config):
    if config.model_type == 'cnn1d':
        model = CNN1D(
            input_channels=1,
            num_classes=config.num_classes,
            channels=config.cnn_channels,
            kernel_size=config.kernel_size,
            dropout=config.dropout_cnn
        )
    elif config.model_type == 'transformer':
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
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")
    return model.to(config.device)

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # вероятность класса 1
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, np.array(all_labels), np.array(all_probs)

def train_fold(train_idx, val_idx, paths, labels, config, fold):
    # Создаём датасеты
    train_paths = [paths[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_paths = [paths[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    train_dataset = VAIDDataset(train_paths, train_labels, config)
    val_dataset = VAIDDataset(val_paths, val_labels, config)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    model = create_model(config)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    early_stopping = EarlyStopping(patience=7, verbose=True)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_loss = np.inf

    for epoch in range(config.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, config.device)
        val_loss, val_acc, val_labels_epoch, val_probs_epoch = validate(model, val_loader, criterion, config.device)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"Fold {fold} | Epoch {epoch+1}/{config.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        scheduler.step(val_loss)

        # Сохраняем лучшую модель для этого фолда (по валидационной потере)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict()

        early_stopping(val_loss, model, config.model_save_path.replace('.pth', f'_fold{fold}.pth'))
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    # После обучения фолда вычисляем метрики на валидации с лучшей моделью
    model.load_state_dict(best_model_state)
    _, _, val_labels, val_probs = validate(model, val_loader, criterion, config.device)
    val_preds = (val_probs >= 0.5).astype(int)
    metrics = calculate_metrics(val_labels, val_preds, val_probs)
    metrics['loss'] = val_loss

    return metrics, best_model_state, (train_losses, val_losses, train_accs, val_accs)

def main():
    config = Config()
    print(f"Using device: {config.device}")

    # Сбор данных
    paths, labels = get_file_paths_and_labels(config.data_dir)
    print(f"Found {len(paths)} files: {sum(labels)} pest, {len(labels)-sum(labels)} no_pest")

    # Стратифицированная кросс-валидация
    skf = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.random_seed)
    fold_results = []
    best_overall_val_loss = np.inf
    best_model_state = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\n========== Fold {fold+1}/{config.n_folds} ==========")
        metrics, model_state, curves = train_fold(train_idx, val_idx, paths, labels, config, fold+1)
        metrics['fold'] = fold+1
        fold_results.append(metrics)

        if metrics['loss'] < best_overall_val_loss:  # добавим 'loss' в метрики
            best_overall_val_loss = metrics['loss']
            best_model_state = model_state

        print(f"Fold {fold+1} metrics: {metrics}")

    # Сохраняем результаты кросс-валидации
    results_df = pd.DataFrame(fold_results)
    results_df.to_csv(os.path.join(config.reports_dir, 'cv_results.csv'), index=False)

    # Обучаем финальную модель на всех данных с лучшими гиперпараметрами (опционально)
    # и сохраняем её как best_model.pth
    if best_model_state is not None:
        torch.save(best_model_state, config.model_save_path)
        print(f"Best model saved to {config.model_save_path}")

    # Вывод итоговых метрик
    mean_metrics = results_df.mean(numeric_only=True)
    std_metrics = results_df.std(numeric_only=True)
    print("\n=== Cross-validation results ===")
    for metric in mean_metrics.index:
        print(f"{metric}: {mean_metrics[metric]:.4f} ± {std_metrics[metric]:.4f}")

if __name__ == "__main__":
    main()