import torch
import argparse
from PIL import Image
import numpy as np
import os
from collections import Counter
from torchvision import transforms

from src import config
from src.model import UNet
from src.dataset import CLASS_NAMES, CLASS_TO_IDX
from src.utils import show_validation_samples

def dice_per_sample_simple(pred_mask, true_mask, num_classes):
    """Вычисляет Dice для одного изображения (numpy или тензор)"""
    if torch.is_tensor(pred_mask):
        pred_mask = pred_mask.cpu().numpy()
    if torch.is_tensor(true_mask):
        true_mask = true_mask.cpu().numpy()
    dice_list = []
    for cls in range(num_classes):
        pred_inds = (pred_mask == cls)
        true_inds = (true_mask == cls)
        intersection = np.logical_and(pred_inds, true_inds).sum()
        dice = (2. * intersection) / (pred_inds.sum() + true_inds.sum() + 1e-6)
        dice_list.append(dice)
    return np.mean(dice_list)

def load_model(model_path, device):
    model = UNet(n_channels=3, n_classes=config.NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def predict_image(model, image_path, device):
    transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output, dim=1).squeeze(0).cpu()
        probs = torch.softmax(output, dim=1).squeeze(0).cpu()

    return image, input_tensor.squeeze(0).cpu(), pred, probs

def get_dominant_class(pred_mask, class_names):
    flat = pred_mask.flatten()
    counter = Counter(flat)
    if not counter:
        return "Unknown", 0.0
    dominant_class_idx, count = counter.most_common(1)[0]
    total = flat.size
    return class_names[dominant_class_idx], count / total

def load_model_metrics():
    metrics_path = os.path.join(config.REPORTS_DIR, 'metrics.txt')
    best_iou = "N/A"
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            for line in f:
                if 'Best validation mIoU' in line:
                    best_iou = line.strip().split(':')[-1].strip()
                    break
    return best_iou

def run_inference(image_path=None):
    device = config.DEVICE
    model = load_model(config.MODEL_SAVE_PATH, device)

    if image_path is None:
        from src.dataset import EuroSATDataset, random_split
        full_dataset = EuroSATDataset(config.DATA_ROOT, transform=None)
        val_size = int(len(full_dataset) * config.VAL_SPLIT)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(
            full_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(config.RANDOM_SEED)
        )
        idx = np.random.randint(len(val_dataset))
        img_path, label = val_dataset.dataset.images[val_dataset.indices[idx]], val_dataset.dataset.labels[val_dataset.indices[idx]]
        image_path = img_path
        print(f"Using random validation image: {image_path}")

    pil_image, img_tensor, pred_mask, probs = predict_image(model, image_path, device)

    class_name = os.path.basename(os.path.dirname(image_path))
    if class_name in CLASS_TO_IDX:
        true_label = CLASS_TO_IDX[class_name]
        true_mask = np.ones((config.IMG_SIZE, config.IMG_SIZE), dtype=np.int64) * true_label
        true_mask_tensor = torch.tensor(true_mask)
        dice = dice_per_sample_simple(pred_mask, true_mask_tensor, config.NUM_CLASSES)
        print(f"Dice coefficient for this image: {dice:.4f}")
    else:
        true_mask_tensor = None
        dice = None
        print("Warning: could not determine ground truth class for this image.")

    dominant_class, fraction = get_dominant_class(pred_mask.numpy(), CLASS_NAMES)
    print(f"Dominant class in prediction: {dominant_class} ({fraction*100:.1f}% of pixels)")

    confidence = probs.max(dim=0)[0].mean().item()
    print(f"Average confidence: {confidence:.4f}")

    best_iou = load_model_metrics()
    print(f"Model best validation IoU: {best_iou}")

    # Формируем строку метрик для отображения на графике
    if dice is not None:
        metrics_text = f"Dice: {dice:.3f} | Dominant: {dominant_class} ({fraction:.1%}) | Confidence: {confidence:.3f}\nModel best IoU: {best_iou}"
    else:
        metrics_text = f"Dominant: {dominant_class} ({fraction:.1%}) | Confidence: {confidence:.3f}\nModel best IoU: {best_iou}"

    sample_images = [img_tensor]
    sample_true = [true_mask_tensor] if true_mask_tensor is not None else [None]
    sample_pred = [pred_mask]
    sample_dice = [dice] if dice is not None else [0.0]

    save_path = os.path.join(config.REPORTS_DIR, 'inference_result.png')
    show_validation_samples(
        sample_images,
        sample_true,
        sample_pred,
        sample_dice,
        CLASS_NAMES,
        save_path=save_path,
        show_legend=True,
        metrics_text=metrics_text
    )
    print(f"Prediction visualization saved to {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, default=None, help='Path to image file')
    args = parser.parse_args()
    run_inference(args.image_path)