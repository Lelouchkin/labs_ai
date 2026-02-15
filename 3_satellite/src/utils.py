import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os
from src import config

def iou_score(pred, target, num_classes, smooth=1e-6):
    """
    Вычисляет mean IoU (по классам) для батча.
    pred: (N, H, W) с индексами классов
    target: (N, H, W) с индексами классов
    """
    iou_list = []
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    for cls in range(num_classes):
        pred_inds = (pred == cls)
        target_inds = (target == cls)
        intersection = np.logical_and(pred_inds, target_inds).sum()
        union = np.logical_or(pred_inds, target_inds).sum()
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        iou_list.append(iou)
    return np.mean(iou_list)

def dice_coefficient(pred, target, num_classes, smooth=1e-6):
    dice_list = []
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    for cls in range(num_classes):
        pred_inds = (pred == cls)
        target_inds = (target == cls)
        intersection = np.logical_and(pred_inds, target_inds).sum()
        dice = (2. * intersection) / (pred_inds.sum() + target_inds.sum() + smooth)
        dice_list.append(dice)
    return np.mean(dice_list)

def plot_training_curves(train_losses, val_losses, train_ious, val_ious, filename='training_curves.png'):
    epochs = range(1, len(train_losses)+1)
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, 'b-', label='Train loss')
    plt.plot(epochs, val_losses, 'r-', label='Val loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss curves')

    plt.subplot(1,2,2)
    plt.plot(epochs, train_ious, 'b-', label='Train mIoU')
    plt.plot(epochs, val_ious, 'r-', label='Val mIoU')
    plt.xlabel('Epochs')
    plt.ylabel('mIoU')
    plt.legend()
    plt.title('mIoU curves')

    plt.tight_layout()
    plt.savefig(os.path.join(config.REPORTS_DIR, filename))
    plt.close()

def plot_confusion_matrix(all_preds, all_targets, class_names, filename='confusion_matrix.png'):
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(config.REPORTS_DIR, filename))
    plt.close()

def visualize_prediction(image, true_mask, pred_mask, class_names, save_path=None):
    """
    image: тензор (C, H, W) или numpy (H,W,C)
    true_mask, pred_mask: (H,W) с индексами классов (может быть None)
    """
    if torch.is_tensor(image):
        image = image.cpu().numpy().transpose(1,2,0)
        # Денормализация (приблизительная)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)
    if torch.is_tensor(true_mask):
        true_mask = true_mask.cpu().numpy()
    if torch.is_tensor(pred_mask):
        pred_mask = pred_mask.cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Отображение истинной маски, если она есть
    if true_mask is not None:
        axes[1].imshow(true_mask, cmap='tab10', vmin=0, vmax=len(class_names)-1)
        axes[1].set_title('True Mask')
    else:
        axes[1].text(0.5, 0.5, 'No Ground Truth', ha='center', va='center')
        axes[1].set_title('True Mask (missing)')
    axes[1].axis('off')

    axes[2].imshow(pred_mask, cmap='tab10', vmin=0, vmax=len(class_names)-1)
    axes[2].set_title('Predicted Mask')
    axes[2].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()

def show_validation_samples(images, true_masks, pred_masks, dice_scores, class_names, 
                            save_path=None, show_legend=True, metrics_text=None):
    """
    Отображает до 6 примеров сегментации.
    Для одного изображения создаёт улучшенный layout с вертикальной цветовой шкалой и текстом метрик.
    
    Parameters:
        images: список тензоров (C,H,W) оригиналов
        true_masks: список тензоров (H,W) истинных масок (или None)
        pred_masks: список тензоров (H,W) предсказаний
        dice_scores: список значений Dice для каждого примера
        class_names: список названий классов
        save_path: путь для сохранения изображения
        show_legend: показывать ли цветовую шкалу (только для одного изображения)
        metrics_text: строка с метриками для отображения под графиками (только для одного изображения)
    """
    n_samples = len(images)
    assert n_samples <= 6, "Максимум 6 примеров"
    
    if n_samples == 1 and show_legend:
        # Используем GridSpec для точного расположения
        fig = plt.figure(figsize=(10, 8))
        gs = gridspec.GridSpec(4, 2, width_ratios=[1, 0.2], height_ratios=[1, 1, 1, 0.3])
        
        # Оригинал
        ax0 = plt.subplot(gs[0, 0])
        # Истина
        ax1 = plt.subplot(gs[1, 0])
        # Предсказание
        ax2 = plt.subplot(gs[2, 0])
        # Место для текста метрик
        ax_text = plt.subplot(gs[3, :])
        # Легенда (цветовая шкала)
        ax_cbar = plt.subplot(gs[:, 1])
        
        # Обработка изображений
        img = images[0]
        if torch.is_tensor(img):
            img = img.cpu().numpy().transpose(1,2,0)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = std * img + mean
            img = np.clip(img, 0, 1)
        
        # Оригинал
        ax0.imshow(img)
        ax0.set_title('Original Image')
        ax0.axis('off')
        
        # Истинная маска
        true = true_masks[0]
        if true is not None:
            if torch.is_tensor(true):
                true = true.cpu().numpy()
            im = ax1.imshow(true, cmap='tab10', vmin=0, vmax=len(class_names)-1)
            ax1.set_title('True Mask')
        else:
            ax1.text(0.5, 0.5, 'No Ground Truth', ha='center', va='center')
            ax1.set_title('True Mask (missing)')
        ax1.axis('off')
        
        # Предсказание
        pred = pred_masks[0]
        if torch.is_tensor(pred):
            pred = pred.cpu().numpy()
        im2 = ax2.imshow(pred, cmap='tab10', vmin=0, vmax=len(class_names)-1)
        ax2.set_title(f'Predicted Mask (Dice: {dice_scores[0]:.3f})')
        ax2.axis('off')
        
        # Цветовая шкала с подписями классов
        cbar = fig.colorbar(im2, cax=ax_cbar, ticks=range(len(class_names)))
        cbar.ax.set_yticklabels(class_names)
        cbar.set_label('Classes', rotation=270, labelpad=15)
        
        # Текст с метриками
        if metrics_text:
            ax_text.text(0.5, 0.5, metrics_text, ha='center', va='center', 
                         fontsize=12, transform=ax_text.transAxes, 
                         bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
        ax_text.axis('off')
        
        plt.tight_layout()
    else:
        # Стандартный layout для нескольких изображений (без легенды и метрик)
        fig, axes = plt.subplots(3, n_samples, figsize=(4 * n_samples, 8))
        if n_samples == 1:
            axes = axes.reshape(3, 1)
        
        for i in range(n_samples):
            # Оригинал
            img = images[i]
            if torch.is_tensor(img):
                img = img.cpu().numpy().transpose(1,2,0)
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = std * img + mean
                img = np.clip(img, 0, 1)
            axes[0, i].imshow(img)
            axes[0, i].set_title(f'Original {i+1}')
            axes[0, i].axis('off')
            
            # Истина
            true = true_masks[i]
            if true is not None:
                if torch.is_tensor(true):
                    true = true.cpu().numpy()
                axes[1, i].imshow(true, cmap='tab10', vmin=0, vmax=len(class_names)-1)
                axes[1, i].set_title('True mask')
            else:
                axes[1, i].text(0.5, 0.5, 'No GT', ha='center', va='center', fontsize=12)
                axes[1, i].set_title('True mask (missing)')
            axes[1, i].axis('off')
            
            # Предсказание
            pred = pred_masks[i]
            if torch.is_tensor(pred):
                pred = pred.cpu().numpy()
            axes[2, i].imshow(pred, cmap='tab10', vmin=0, vmax=len(class_names)-1)
            axes[2, i].set_title(f'Pred (Dice: {dice_scores[i]:.3f})')
            axes[2, i].axis('off')
        
        plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show(block=False)
    plt.pause(5)
    plt.close()