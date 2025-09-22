#!/usr/bin/env python3
"""
Quick Start Script for Academic Experiments

This script helps you start your experiments immediately with optimal configurations
for your 140G GPU memory setup.

Usage:
    python start_experiments.py --data_root /path/to/cityscapes --mode [quick|full|test]
"""

import argparse
import os
import subprocess
import sys
import time


def check_gpu_memory():
    """Check available GPU memory."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"🖥️  Detected GPU Memory: {gpu_memory:.1f}G")
            return gpu_memory
        else:
            print("❌ No CUDA GPU detected!")
            return 0
    except ImportError:
        print("❌ PyTorch not installed!")
        return 0


def run_command(command, description):
    """Run a command with proper error handling."""
    print(f"\n🚀 {description}")
    print(f"📝 Command: {command}")
    print("=" * 60)

    try:
        result = subprocess.run(
            command, shell=True, check=True, capture_output=False, text=True
        )
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed with error: {e}")
        return False


def quick_experiment(data_root):
    """Run quick experiment for immediate results."""
    print("\n🏃‍♂️ QUICK EXPERIMENT MODE")
    print("=" * 50)
    print("This will run a fast experiment to verify everything works.")
    print("Estimated time: 2-4 hours")

    commands = [
        (
            f"python src/quick_improve.py --data_root {data_root} --epochs 50 --batch_size 16",
            "Quick Performance Improvement",
        ),
        (
            f"python src/comprehensive_ablation.py --data_root {data_root} --epochs 30 --categories architecture loss_functions",
            "Quick Ablation Study",
        ),
    ]

    for command, description in commands:
        success = run_command(command, description)
        if not success:
            print(f"❌ Stopping due to failure in: {description}")
            return False

    return True


def full_experiment(data_root):
    """Run full experiment for best results."""
    print("\n🎯 FULL EXPERIMENT MODE")
    print("=" * 50)
    print("This will run the complete experiment suite for academic reporting.")
    print("Estimated time: 2-3 days")

    # Ask for confirmation
    response = input("\n⚠️  This will take 2-3 days. Continue? (y/N): ")
    if response.lower() != "y":
        print("Experiment cancelled.")
        return False

    commands = [
        (
            f"python src/train_best_model.py --data_root {data_root} --epochs 200 --mode single --cross_validation",
            "Best Model Training with Cross-Validation",
        ),
        (
            f"python src/comprehensive_ablation.py --data_root {data_root} --epochs 100 --categories all",
            "Comprehensive Ablation Study",
        ),
        (
            f"python src/train_best_model.py --data_root {data_root} --epochs 150 --mode ensemble",
            "Ensemble Model Training",
        ),
    ]

    for i, (command, description) in enumerate(commands, 1):
        print(f"\n📋 Stage {i}/{len(commands)}: {description}")
        success = run_command(command, description)
        if not success:
            print(f"❌ Stopping due to failure in: {description}")
            return False

        # Save progress
        with open("experiment_progress.txt", "w") as f:
            f.write(f"Completed stage {i}/{len(commands)}: {description}\n")
            f.write(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    return True


def test_experiment(data_root):
    """Run test experiment to verify setup."""
    print("\n🧪 TEST EXPERIMENT MODE")
    print("=" * 50)
    print("This will run a minimal test to verify your setup.")
    print("Estimated time: 30-60 minutes")

    commands = [
        (
            f"python src/quick_improve.py --data_root {data_root} --epochs 5 --batch_size 8",
            "Quick Setup Test",
        )
    ]

    for command, description in commands:
        success = run_command(command, description)
        if not success:
            print(f"❌ Setup test failed: {description}")
            return False

    print("\n✅ Setup test passed! You can now run full experiments.")
    return True


def print_recommendations(gpu_memory):
    """Print recommendations based on GPU memory."""
    print("\n💡 RECOMMENDATIONS BASED ON YOUR HARDWARE")
    print("=" * 50)

    if gpu_memory >= 100:
        print("🎉 Excellent! With 140G GPU memory, you can:")
        print("   • Use batch_size=20-32 for faster training")
        print("   • Train at resolution 512×1024 or even higher")
        print("   • Run multiple experiments in parallel")
        print("   • Use the largest models (DeepLabV3+) without issues")

        print("\n🚀 RECOMMENDED CONFIGURATION:")
        print("   • Model: DeepLabV3+")
        print("   • Batch size: 20-24")
        print("   • Resolution: 512×1024")
        print("   • Epochs: 200 for best model, 100 for ablation")

    elif gpu_memory >= 40:
        print("👍 Good! With your GPU memory, you can:")
        print("   • Use batch_size=12-16")
        print("   • Train at resolution 512×1024")
        print("   • Use all model architectures")

    elif gpu_memory >= 10:
        print("⚠️  Limited GPU memory. Recommendations:")
        print("   • Use batch_size=4-8")
        print("   • Train at resolution 256×512")
        print("   • Start with smaller models (UNet)")

    else:
        print("❌ Insufficient GPU memory for optimal training.")
        print("   • Consider using CPU or upgrading hardware")


def main():
    parser = argparse.ArgumentParser(
        description="Quick start script for academic experiments"
    )
    parser.add_argument(
        "--data_root", type=str, required=True, help="Path to Cityscapes dataset"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["quick", "full", "test"],
        default="quick",
        help="Experiment mode: test (verify setup), quick (2-4 hours), full (2-3 days)",
    )

    args = parser.parse_args()

    print("🎓 Academic Experiment Quick Start")
    print("=" * 50)
    print(f"Data root: {args.data_root}")
    print(f"Mode: {args.mode}")

    # Check if data path exists
    if not os.path.exists(args.data_root):
        print(f"❌ Data path does not exist: {args.data_root}")
        print("Please check your Cityscapes dataset path.")
        sys.exit(1)

    # Check GPU memory
    gpu_memory = check_gpu_memory()
    print_recommendations(gpu_memory)

    # Check if source files exist
    required_files = [
        "src/train_best_model.py",
        "src/comprehensive_ablation.py",
        "src/quick_improve.py",
    ]

    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print(f"\n❌ Missing required files: {missing_files}")
        print("Please ensure all source files are present.")
        sys.exit(1)

    print(f"\n🎯 Starting {args.mode} experiment...")

    # Run experiment based on mode
    if args.mode == "test":
        success = test_experiment(args.data_root)
    elif args.mode == "quick":
        success = quick_experiment(args.data_root)
    elif args.mode == "full":
        success = full_experiment(args.data_root)

    if success:
        print("\n🎉 EXPERIMENT COMPLETED SUCCESSFULLY!")
        print("\n📊 Next steps:")
        print("1. Check results in the 'results/' directory")
        print("2. Review generated reports and visualizations")
        print("3. Use the analysis for your academic report")

        if args.mode == "test":
            print("\n🚀 Ready for full experiments! Run:")
            print(
                f"   python start_experiments.py --data_root {args.data_root} --mode quick"
            )
        elif args.mode == "quick":
            print("\n🎯 For comprehensive results, run:")
            print(
                f"   python start_experiments.py --data_root {args.data_root} --mode full"
            )
    else:
        print("\n❌ EXPERIMENT FAILED!")
        print("Please check the error messages above and fix any issues.")
        sys.exit(1)


if __name__ == "__main__":
    main()
