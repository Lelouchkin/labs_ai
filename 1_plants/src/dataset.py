import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from sklearn.model_selection import train_test_split
from src import config  # изменено

class PlantVillageDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomRotation(config.TRAIN_TRANSFORMS["random_rotation"]),
        transforms.RandomHorizontalFlip(config.TRAIN_TRANSFORMS["random_horizontal_flip"]),
        transforms.RandomVerticalFlip(config.TRAIN_TRANSFORMS["random_vertical_flip"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, val_transform

def load_data(data_dir):
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    image_paths = []
    labels = []
    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(cls_dir, fname))
                labels.append(class_to_idx[cls])
    return image_paths, labels, classes

def split_data(image_paths, labels, val_size=0.15, test_size=0.15, random_state=42):
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels, test_size=(val_size+test_size), random_state=random_state, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=test_size/(val_size+test_size), random_state=random_state, stratify=y_temp
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def create_dataloaders(data_dir, batch_size=config.BATCH_SIZE):
    image_paths, labels, classes = load_data(data_dir)
    config.NUM_CLASSES = len(classes)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(image_paths, labels)

    train_transform, val_transform = get_transforms()

    train_dataset = PlantVillageDataset(X_train, y_train, transform=train_transform)
    val_dataset = PlantVillageDataset(X_val, y_val, transform=val_transform)
    test_dataset = PlantVillageDataset(X_test, y_test, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader, classes