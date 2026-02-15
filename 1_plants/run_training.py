#!/usr/bin/env python
import sys
from src.train import main
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--reports_dir", type=str, required=True)
    args = parser.parse_args()
    sys.exit(main(args.data_dir, args.model_dir, args.reports_dir))