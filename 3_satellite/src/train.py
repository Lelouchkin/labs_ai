import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from src import config
from src.dataset import get_dataloaders, CLASS_NAMES
from src.model import UNet
from src.utils import iou_score, dice_coefficient, plot_training_curves, plot_confusion_matrix, show_validation_samples

def dice_per_sample(pred, target, num_classes, smooth=1e-6):
    """Dice coefficient для одного изображения (среднее по классам)"""
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    dice_list = []
    for cls in range(num_classes):
        pred_inds = (pred == cls)
        target_inds = (target == cls)
        intersection = np.logical_and(pred_inds, target_inds).sum()
        dice = (2. * intersection) / (pred_inds.sum() + target_inds.sum() + smooth)
        dice_list.append(dice)
    return np.mean(dice_list)

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []

    for images, masks in tqdm(loader, desc='Training'):
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)  # (B, C, H, W)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs, dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())

    avg_loss = total_loss / len(loader.dataset)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    iou = iou_score(all_preds, all_targets, config.NUM_CLASSES)
    dice = dice_coefficient(all_preds, all_targets, config.NUM_CLASSES)
    return avg_loss, iou, dice

def validate(model, loader, criterion, device, return_samples=False):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_images = []   # для хранения изображений
    with torch.no_grad():
        for images, masks in tqdm(loader, desc='Validation'):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(masks.cpu())
            if return_samples:
                all_images.append(images.cpu())  # сохраняем изображения
    avg_loss = total_loss / len(loader.dataset)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    iou = iou_score(all_preds, all_targets, config.NUM_CLASSES)
    dice = dice_coefficient(all_preds, all_targets, config.NUM_CLASSES)
    if return_samples:
        all_images = torch.cat(all_images)
        return avg_loss, iou, dice, all_preds.numpy(), all_targets.numpy(), all_images
    else:
        return avg_loss, iou, dice, all_preds.numpy(), all_targets.numpy()

def run_training():
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(config.REPORTS_DIR, 'logs'))

    train_loader, val_loader = get_dataloaders()
    model = UNet(n_channels=3, n_classes=config.NUM_CLASSES).to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

    best_val_iou = 0.0
    train_losses, val_losses = [], []
    train_ious, val_ious = [], []

    for epoch in range(1, config.EPOCHS+1):
        print(f'Epoch {epoch}/{config.EPOCHS}')

        train_loss, train_iou, train_dice = train_one_epoch(model, train_loader, criterion, optimizer, config.DEVICE)
        # Валидация с return_samples=True для получения всех изображений
        val_loss, val_iou, val_dice, val_preds, val_targets, val_images = validate(
            model, val_loader, criterion, config.DEVICE, return_samples=True
        )

        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_ious.append(train_iou)
        val_ious.append(val_iou)

        print(f'Train Loss: {train_loss:.4f}, Train mIoU: {train_iou:.4f}, Train Dice: {train_dice:.4f}')
        print(f'Val Loss: {val_loss:.4f}, Val mIoU: {val_iou:.4f}, Val Dice: {val_dice:.4f}')

        # Логирование в TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('IoU/train', train_iou, epoch)
        writer.add_scalar('IoU/val', val_iou, epoch)

        # Сохранение лучшей модели
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f'New best model saved with mIoU: {val_iou:.4f}')
            # Сохраняем confusion matrix для лучшей модели
            plot_confusion_matrix(val_preds.ravel(), val_targets.ravel(),
                                  class_names=CLASS_NAMES,
                                  filename='confusion_matrix_best.png')

        # Визуализация 6 случайных примеров из валидации
        n_val = len(val_images)
        num_samples = min(6, n_val)
        if num_samples > 0:
            indices = np.random.choice(n_val, num_samples, replace=False)
            
            # Собираем данные для визуализации
            sample_images = [val_images[i] for i in indices]
            sample_true = [torch.tensor(val_targets[i]) for i in indices]
            sample_pred = [torch.tensor(val_preds[i]) for i in indices]
            
            # Вычисляем Dice для каждого выбранного примера
            sample_dice = []
            for idx in indices:
                pred_tensor = torch.tensor(val_preds[idx])
                target_tensor = torch.tensor(val_targets[idx])
                dice_val = dice_per_sample(pred_tensor, target_tensor, config.NUM_CLASSES)
                sample_dice.append(dice_val)
            
            # Отображаем 6 примеров
            show_validation_samples(
                sample_images, 
                sample_true, 
                sample_pred, 
                sample_dice, 
                CLASS_NAMES,
                save_path=os.path.join(config.REPORTS_DIR, f'validation_samples_epoch_{epoch}.png')
            )

    writer.close()

    # Сохраняем кривые обучения
    plot_training_curves(train_losses, val_losses, train_ious, val_ious)

    # Сохраняем финальные метрики в файл
    with open(os.path.join(config.REPORTS_DIR, 'metrics.txt'), 'w') as f:
        f.write(f'Best validation mIoU: {best_val_iou:.4f}\n')
        f.write(f'Final train mIoU: {train_ious[-1]:.4f}\n')
        f.write(f'Final val mIoU: {val_ious[-1]:.4f}\n')