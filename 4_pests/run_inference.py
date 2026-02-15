# run_inference.py
from src.predict import predict
import argparse
from src.config import Config

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True)
    args = parser.parse_args()
    config = Config()
    predict(args.file, config)