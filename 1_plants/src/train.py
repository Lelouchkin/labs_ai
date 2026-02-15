import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import create_dataloaders
from src.model import get_model
from src.utils import compute_metrics, plot_confusion_matrix, plot_training_history, save_metrics_to_file
from src import config  # изменено

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def main(data_dir, model_dir, reports_dir):
    device = config.DEVICE
    print(f"Using device: {device}")

    # Создаём директории, если их нет
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # Загрузка данных
    train_loader, val_loader, test_loader, classes = create_dataloaders(data_dir)
    print(f"Number of classes: {len(classes)}")
    print(f"Classes: {classes}")

    # Модель
    model = get_model(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.1)

    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(1, config.EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.EPOCHS}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Сохраняем лучшую модель
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pth"))
            print("Best model saved!")

    # Оценка на тестовом наборе
    print("\nEvaluating on test set...")
    model.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pth")))
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    acc, f1_macro, f1_micro, cm, report = compute_metrics(all_labels, all_preds, classes)
    print(f"Test Accuracy: {acc:.4f}")
    print(f"F1 Macro: {f1_macro:.4f}")
    print(f"F1 Micro: {f1_micro:.4f}")
    print("\nClassification Report:")
    print(report)

    # Сохраняем результаты
    plot_confusion_matrix(cm, classes, os.path.join(reports_dir, "confusion_matrix.png"))
    plot_training_history(history, os.path.join(reports_dir, "training_curves.png"))
    save_metrics_to_file(acc, f1_macro, f1_micro, report, os.path.join(reports_dir, "metrics.txt"))

    print(f"Reports saved to {reports_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=config.DATA_DIR)
    parser.add_argument("--model_dir", type=str, default=config.MODEL_DIR)
    parser.add_argument("--reports_dir", type=str, default=config.REPORTS_DIR)
    args = parser.parse_args()

    main(args.data_dir, args.model_dir, args.reports_dir)