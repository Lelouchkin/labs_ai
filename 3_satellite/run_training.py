from src.train import run_training
import torch
from src import config

if __name__ == '__main__':
    print(f"Using device: {config.DEVICE}")
    if config.DEVICE.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: GPU not found, training on CPU (this may be slow)")
    run_training()