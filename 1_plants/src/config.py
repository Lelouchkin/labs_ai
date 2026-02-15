import torch

# Пути (можно переопределить через аргументы командной строки)
DATA_DIR = "data/plantvillage/raw/color"
MODEL_DIR = "models"
REPORTS_DIR = "reports"

# Параметры обучения
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-4
NUM_CLASSES = None  # будет определено автоматически из данных
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Аугментация
TRAIN_TRANSFORMS = {
    "random_rotation": 20,
    "random_horizontal_flip": True,
    "random_vertical_flip": True,
    "normalize": True,
}