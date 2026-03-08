#!/usr/bin/env python3
"""
Main training entry point for SSL pretraining.
This script is called by the data-distributed-execution framework.
"""
import os
import sys
import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="SSL Training Entry Point")
    parser.add_argument("--method", type=str, required=True, 
                       choices=["simclr", "dino", "mae"],
                       help="SSL method to train")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for checkpoints and logs")
    parser.add_argument("--training_args", nargs="*", default=[], 
                       help="Additional training arguments")
    
    # Parse known args to handle both our args and the original framework args
    args, unknown_args = parser.parse_known_args()
    
    # Map method to script
    script_map = {
        "simclr": "train_simclr.py",
        "dino": "train_dino.py", 
        "mae": "train_mae.py"
    }
    
    script_name = script_map[args.method]
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    
    # Build command with all arguments
    cmd = [sys.executable, script_path, "--output_dir", args.output_dir] + args.training_args + unknown_args
    
    print(f"Running {args.method} training with command: {' '.join(cmd)}")
    
    # Run the training script
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Training failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("Training interrupted by user")
        sys.exit(1)


if __name__ == "__main__":
    main()
