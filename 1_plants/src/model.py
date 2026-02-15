import torch.nn as nn
from torchvision import models

def get_model(num_classes):
    # Загружаем предобученную EfficientNet-B0 из torchvision
    model = models.efficientnet_b0(weights='DEFAULT')
    # Заменяем классификатор
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes)
    )
    return model