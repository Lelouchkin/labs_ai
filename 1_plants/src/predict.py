import torch
from PIL import Image
from torchvision import transforms
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import get_model
from src.dataset import load_data
from src import config  # изменено

def predict_image(image_path, model_path, class_names):
    device = config.DEVICE
    model = get_model(num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        prob = torch.softmax(outputs, dim=1)

    class_idx = predicted.item()
    class_name = class_names[class_idx]
    confidence = prob[0, class_idx].item()

    return class_name, confidence

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=config.DATA_DIR, help="Необходимо для получения списка классов")
    args = parser.parse_args()

    _, _, class_names = load_data(args.data_dir)
    class_name, confidence = predict_image(args.image_path, args.model_path, class_names)
    print(f"Predicted class: {class_name} (confidence: {confidence:.4f})")