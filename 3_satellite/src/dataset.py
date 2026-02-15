import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, random_split
from torchvision import transforms
from src import config  # изменён импорт

# Словарь для преобразования имени папки в индекс класса
CLASS_NAMES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
    'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
    'River', 'SeaLake'
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

class EuroSATDataset(Dataset):
    def __init__(self, root_dir, transform=None, target_transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.target_transform = target_transform
        self.images = []
        self.labels = []

        # Собираем все пути к изображениям и соответствующие метки
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.images.append(os.path.join(class_dir, img_name))
                    self.labels.append(CLASS_TO_IDX[class_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert('RGB')
        # Создаём маску: для каждого пикселя ставим метку класса
        mask = np.ones((config.IMG_SIZE, config.IMG_SIZE), dtype=np.int64) * label

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            mask = self.target_transform(mask)

        return image, torch.tensor(mask, dtype=torch.long)

def get_dataloaders():
    # Трансформации для изображений
    train_transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Для маски трансформации не нужны (кроме приведения к тензору), но можно добавить
    target_transform = transforms.Compose([
        transforms.ToTensor()  # приведёт к float, но нам нужен long, поэтому ниже преобразуем
    ])

    full_dataset = EuroSATDataset(config.DATA_ROOT, transform=train_transform)

    # Разделение на train/val
    val_size = int(len(full_dataset) * config.VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.RANDOM_SEED)
    )

    # Для валидации используем transform без аугментаций
    val_dataset.dataset.transform = val_transform

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY
    )

    return train_loader, val_loader