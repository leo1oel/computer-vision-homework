#!/usr/bin/env python3
"""
Quick start script for improved semantic segmentation training
Handles common issues and provides easy-to-use commands
"""

import argparse
import os
import subprocess
import sys


def check_dependencies():
    """Check if required dependencies are installed"""
    print("Checking dependencies...")

    try:
        import torch

        print(f"✓ PyTorch {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not found")
        return False

    try:
        import sklearn

        print(f"✓ scikit-learn {sklearn.__version__}")
    except ImportError:
        print("✗ scikit-learn not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "scikit-learn"])

    try:
        import pandas

        print(f"✓ pandas {pandas.__version__}")
    except ImportError:
        print("✗ pandas not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "pandas"])

    try:
        import seaborn

        print(f"✓ seaborn {seaborn.__version__}")
    except ImportError:
        print("✗ seaborn not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "seaborn"])

    try:
        import network.modeling

        print("✓ Network modules available")
    except ImportError:
        print("✗ Network modules not found")
        return False

    return True


def run_basic_training(data_root, gpu_id=0, enable_vis=False):
    """Run basic training without cross validation for quick testing"""
    print("Running basic training (single fold for testing)...")

    cmd = [
        sys.executable,
        "main_improved.py",
        "--dataset",
        "cityscapes",
        "--data_root",
        data_root,
        "--gpu_id",
        str(gpu_id),
        "--lr",
        "0.1",
        "--crop_size",
        "768",
        "--batch_size",
        "16",
        "--output_stride",
        "16",
        "--cv_folds",
        "1",  # Single fold for quick testing
        "--total_itrs",
        "1000",  # Reduced iterations for testing
        "--val_interval",
        "200",
    ]

    if enable_vis:
        cmd.extend(["--enable_vis", "--vis_port", "28333"])

    print(f"Running command: {' '.join(cmd)}")
    return subprocess.run(cmd)


def run_full_training(data_root, gpu_id=0):
    """Run full cross validation training"""
    print("Running full cross validation training...")

    cmd = [
        sys.executable,
        "main_improved.py",
        "--dataset",
        "cityscapes",
        "--data_root",
        data_root,
        "--gpu_id",
        str(gpu_id),
        "--lr",
        "0.1",
        "--crop_size",
        "768",
        "--batch_size",
        "16",
        "--output_stride",
        "16",
        "--cv_folds",
        "5",
        "--total_itrs",
        "15000",
        "--val_interval",
        "500",
    ]

    print(f"Running command: {' '.join(cmd)}")
    return subprocess.run(cmd)


def run_ablation_study(study_type, data_root, gpu_id=0):
    """Run a specific ablation study"""
    print(f"Running {study_type} ablation study...")

    if study_type == "data_augmentation":
        # Test with and without data augmentation
        params = '{"color_jitter": false, "horizontal_flip": false}'
        cmd = [
            sys.executable,
            "main_improved.py",
            "--dataset",
            "cityscapes",
            "--data_root",
            data_root,
            "--gpu_id",
            str(gpu_id),
            "--lr",
            "0.1",
            "--crop_size",
            "768",
            "--batch_size",
            "16",
            "--output_stride",
            "16",
            "--cv_folds",
            "3",
            "--total_itrs",
            "5000",
            "--val_interval",
            "500",
            "--ablation_study",
            "data_augmentation",
            "--ablation_params",
            params,
        ]

    elif study_type == "learning_rate":
        # Test different learning rate
        params = '{"lr": 0.05}'
        cmd = [
            sys.executable,
            "main_improved.py",
            "--dataset",
            "cityscapes",
            "--data_root",
            data_root,
            "--gpu_id",
            str(gpu_id),
            "--lr",
            "0.05",
            "--crop_size",
            "768",
            "--batch_size",
            "16",
            "--output_stride",
            "16",
            "--cv_folds",
            "3",
            "--total_itrs",
            "5000",
            "--val_interval",
            "500",
            "--ablation_study",
            "learning_rate",
            "--ablation_params",
            params,
        ]

    else:
        print(f"Unknown ablation study: {study_type}")
        return None

    print(f"Running command: {' '.join(cmd)}")
    return subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(
        description="Quick start script for semantic segmentation"
    )
    parser.add_argument(
        "command",
        choices=["test", "train", "ablation", "analyze"],
        help="Command to run",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="./datasets/data/cityscapes",
        help="Path to dataset",
    )
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID")
    parser.add_argument(
        "--enable_vis",
        action="store_true",
        help="Enable Visdom visualization (requires server)",
    )
    parser.add_argument(
        "--ablation_type",
        type=str,
        choices=["data_augmentation", "learning_rate"],
        help="Type of ablation study",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Quick Start - Improved Semantic Segmentation")
    print("=" * 60)

    # Check dependencies
    if not check_dependencies():
        print("Please install missing dependencies and try again.")
        return 1

    # Check if data directory exists
    if not os.path.exists(args.data_root):
        print(f"⚠️  Warning: Data directory {args.data_root} does not exist")
        print("Please make sure your dataset is in the correct location")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != "y":
            return 1

    print(f"Data root: {args.data_root}")
    print(f"GPU ID: {args.gpu_id}")
    print()

    # Run the requested command
    if args.command == "test":
        print("Running quick test (1000 iterations, single fold)...")
        result = run_basic_training(args.data_root, args.gpu_id, args.enable_vis)

    elif args.command == "train":
        print("Running full training (15000 iterations, 5-fold CV)...")
        result = run_full_training(args.data_root, args.gpu_id)

    elif args.command == "ablation":
        if not args.ablation_type:
            print("Please specify --ablation_type for ablation studies")
            return 1
        result = run_ablation_study(args.ablation_type, args.data_root, args.gpu_id)

    elif args.command == "analyze":
        print("Analyzing experiment results...")
        cmd = [sys.executable, "analyze_experiments.py"]
        result = subprocess.run(cmd)

    if result and result.returncode == 0:
        print("\n✓ Command completed successfully!")
    else:
        print("\n✗ Command failed or was interrupted")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
