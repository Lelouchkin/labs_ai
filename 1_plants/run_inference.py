#!/usr/bin/env python
import sys
from src.predict import predict_image
from src.dataset import load_data
import argparse
from src import config  # изменено

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=config.DATA_DIR)
    args = parser.parse_args()

    _, _, class_names = load_data(args.data_dir)
    class_name, confidence = predict_image(args.image_path, args.model_path, class_names)
    print(f"Predicted class: {class_name} (confidence: {confidence:.4f})")