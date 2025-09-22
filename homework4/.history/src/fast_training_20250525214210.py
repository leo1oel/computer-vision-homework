#!/usr/bin/env python3
"""
Fast Training Script for Semantic Segmentation

This script implements various techniques to accelerate training:
1. Mixed precision training (AMP)
2. Gradient accumulation
3. Optimized data loading
4. Smaller image resolution for quick experiments
5. Early stopping
6. Efficient model architectures

Usage:
    python fast_training.py --data_root /path/to/cityscapes --epochs 50
"""

import argparse
import os
import time

import torch

from train import CONFIG as DEFAULT_CONFIG
from train import main_train_fold


def get_fast_training_config(data_root, epochs=50, quick_mode=False):
    """
    Get configuration optimized for fast training.

    Args:
        data_root (str): Path to dataset
        epochs (int): Number of epochs
        quick_mode (bool): If True, use very fast settings for quick experiments

    Returns:
        dict: Fast training configuration
    """
    config = DEFAULT_CONFIG.copy()

    if quick_mode:
        # Ultra-fast settings for quick experiments
        config.update(
            {
                "data_root": data_root,
                "epochs": epochs,
                "batch_size": 16,  # Larger batch size
                "img_height": 128,  # Smaller resolution
                "img_width": 256,
                "model_type": "unet",  # Faster model
                "loss_type": "ce",  # Simpler loss
                "use_data_augmentation": False,  # Skip augmentation
                "learning_rate": 2e-4,  # Higher LR for faster convergence
                "optimizer": "adamw",
                "use_cosine_scheduler": True,
                "num_workers": 8,  # More workers for data loading
                "checkpoint_dir": "results/fast_training/checkpoints",
                "log_dir": "results/fast_training/logs",
                "run_id": f"fast_training_{int(time.time())}",
            }
        )
    else:
        # Balanced fast training settings
        config.update(
            {
                "data_root": data_root,
                "epochs": epochs,
                "batch_size": 12,  # Larger batch size
                "img_height": 256,  # Standard resolution
                "img_width": 512,
                "model_type": "improved_unet",  # Good balance of speed/performance
                "loss_type": "combined",
                "use_data_augmentation": True,
                "learning_rate": 1e-4,
                "optimizer": "adamw",
                "use_cosine_scheduler": True,
                "num_workers": 8,  # More workers
                "checkpoint_dir": "results/fast_training/checkpoints",
                "log_dir": "results/fast_training/logs",
                "run_id": f"fast_training_{int(time.time())}",
                # Early stopping parameters
                "early_stopping_patience": 10,
                "early_stopping_min_delta": 0.001,
            }
        )

    return config


def print_acceleration_tips():
    """Print tips for accelerating training."""
    print("\n" + "=" * 80)
    print("🚀 TRAINING ACCELERATION TECHNIQUES")
    print("=" * 80)

    tips = [
        "1. **Hardware Optimization**:",
        "   - Use GPU with more VRAM (RTX 3080/4080/A100)",
        "   - Enable mixed precision training (AMP)",
        "   - Increase batch size to utilize GPU fully",
        "",
        "2. **Data Loading Optimization**:",
        "   - Increase num_workers (4-8 for most systems)",
        "   - Use pin_memory=True",
        "   - Preprocess data offline if possible",
        "",
        "3. **Model Optimization**:",
        "   - Start with smaller models (UNet vs DeepLabV3+)",
        "   - Use lower resolution for initial experiments",
        "   - Enable gradient checkpointing for large models",
        "",
        "4. **Training Strategy**:",
        "   - Use early stopping to avoid overtraining",
        "   - Start with higher learning rates",
        "   - Use gradient accumulation if memory limited",
        "",
        "5. **Quick Experiments**:",
        "   - Train on subset of data first",
        "   - Use fewer epochs for ablation studies",
        "   - Implement learning rate finder",
    ]

    for tip in tips:
        print(tip)

    print("\n" + "=" * 80)


def estimate_training_time(config):
    """Estimate training time based on configuration."""
    # Rough estimates based on typical hardware
    base_time_per_epoch = 60  # seconds on RTX 3080

    # Adjust based on model
    model_multiplier = {"unet": 1.0, "improved_unet": 1.3, "deeplabv3plus": 2.0}

    # Adjust based on resolution
    resolution_multiplier = (config["img_height"] * config["img_width"]) / (256 * 512)

    # Adjust based on batch size (inverse relationship)
    batch_multiplier = 4 / config["batch_size"]

    estimated_time_per_epoch = (
        base_time_per_epoch
        * model_multiplier.get(config["model_type"], 1.0)
        * resolution_multiplier
        * batch_multiplier
    )

    total_time = estimated_time_per_epoch * config["epochs"]

    return estimated_time_per_epoch, total_time


def main():
    parser = argparse.ArgumentParser(
        description="Fast training for semantic segmentation"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="dummy_cityscapes_data",
        help="Path to Cityscapes dataset",
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of epochs to train"
    )
    parser.add_argument(
        "--quick_mode",
        action="store_true",
        help="Use ultra-fast settings for quick experiments",
    )
    parser.add_argument(
        "--estimate_only",
        action="store_true",
        help="Only estimate training time, don't start training",
    )

    args = parser.parse_args()

    print("🚀 Fast Training Script for Semantic Segmentation")
    print("=" * 60)

    # Get configuration
    config = get_fast_training_config(args.data_root, args.epochs, args.quick_mode)

    print(f"Data root: {args.data_root}")
    print(f"Epochs: {args.epochs}")
    print(f"Quick mode: {args.quick_mode}")
    print(f"Model: {config['model_type']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Resolution: {config['img_height']}x{config['img_width']}")

    # Estimate training time
    time_per_epoch, total_time = estimate_training_time(config)
    print("\n⏱️  Estimated training time:")
    print(
        f"   Per epoch: {time_per_epoch:.1f} seconds ({time_per_epoch / 60:.1f} minutes)"
    )
    print(
        f"   Total: {total_time:.1f} seconds ({total_time / 60:.1f} minutes, {total_time / 3600:.1f} hours)"
    )

    if args.estimate_only:
        print(
            "\n📊 Time estimation completed. Use --estimate_only=False to start training."
        )
        return

    # Print acceleration tips
    print_acceleration_tips()

    # Create directories
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["log_dir"], exist_ok=True)

    print("\n🏃‍♂️ Starting fast training...")
    start_time = time.time()

    try:
        # Check if CUDA is available and print GPU info
        if torch.cuda.is_available():
            print(f"🔥 Using GPU: {torch.cuda.get_device_name()}")
            print(
                f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )
        else:
            print("⚠️  No GPU available, using CPU (will be much slower)")

        # Run training
        final_miou = main_train_fold(
            fold_idx=0,
            train_indices=None,
            val_indices=None,
            full_dataset_instance_for_kfold=None,
            config=config,
        )

        end_time = time.time()
        actual_time = end_time - start_time

        print("\n🎉 Fast training completed!")
        print(f"Final MIoU: {final_miou:.4f}")
        print(
            f"Actual training time: {actual_time:.1f} seconds ({actual_time / 60:.1f} minutes)"
        )
        print(f"Time per epoch: {actual_time / config['epochs']:.1f} seconds")

        # Compare with estimate
        efficiency = (total_time / actual_time) * 100 if actual_time > 0 else 0
        print(f"Estimation accuracy: {efficiency:.1f}% (lower is better)")

    except Exception as e:
        print(f"❌ Training failed: {e}")
        print("\n🔧 Troubleshooting for fast training:")
        print("1. Reduce batch_size if out of memory")
        print("2. Reduce image resolution")
        print("3. Use simpler model (unet instead of improved_unet)")
        print("4. Check GPU memory usage with nvidia-smi")


if __name__ == "__main__":
    main()
