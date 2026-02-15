import torch

# Пути
DATA_ROOT = "C:/a_labs_ai/3_satellite/data/EuroSAT/2750"
MODEL_SAVE_PATH = "C:/a_labs_ai/3_satellite/models/best_model.pth"
REPORTS_DIR = "C:/a_labs_ai/3_satellite/reports"

# Параметры данных
NUM_CLASSES = 10  # EuroSAT содержит 10 классов
IMG_SIZE = 64     # изображения 64x64
BATCH_SIZE = 32
NUM_WORKERS = 4

# Параметры обучения
EPOCHS = 5
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = True if DEVICE.type == "cuda" else False

# Размер валидационной выборки
VAL_SPLIT = 0.2
RANDOM_SEED = 42