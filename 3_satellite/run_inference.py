from src.predict import run_inference
import argparse
import torch
from src import config

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, default=None, help='Path to image file')
    args = parser.parse_args()
    
    print(f"Using device: {config.DEVICE}")
    if config.DEVICE.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: GPU not found, inference on CPU (this may be slow)")
    
    run_inference(args.image_path)