#!/usr/bin/env python3
"""
Best Model Training Script for High-End Hardware

This script is optimized for systems with large GPU memory (140G) to achieve
the best possible performance on semantic segmentation.

Usage:
    python train_best_model.py --data_root /path/to/cityscapes --epochs 200
"""

import argparse
import os
import time

import torch

from train import CONFIG as DEFAULT_CONFIG
from train import main_train_fold
from visualize import load_training_history, plot_training_history


def get_best_config_for_large_gpu(data_root, epochs=200):
    """
    Get the best configuration optimized for large GPU memory (140G).

    Args:
        data_root (str): Path to dataset
        epochs (int): Number of epochs

    Returns:
        dict: Optimized configuration for best performance
    """
    config = DEFAULT_CONFIG.copy()

    # Optimize for large GPU memory
    config.update(
        {
            # Dataset - use higher resolution for better results
            "data_root": data_root,
            "img_height": 512,  # Double the resolution
            "img_width": 1024,  # Double the resolution
            "epochs": epochs,
            # Large batch size for stable gradients and better performance
            "batch_size": 16,  # Much larger batch size
            # Best model architecture
            "model_type": "deeplabv3plus",  # Best performing architecture
            # Best loss function
            "loss_type": "combined",
            # Enhanced training settings
            "use_data_augmentation": True,
            "optimizer": "adamw",
            "learning_rate": 2e-4,  # Slightly higher LR for larger batch
            "weight_decay": 1e-4,
            # Better scheduling for longer training
            "use_cosine_scheduler": True,
            "lr_scheduler_patience": 15,
            "lr_scheduler_factor": 0.3,
            # More workers for data loading
            "num_workers": 8,
            # Directories
            "checkpoint_dir": "results/best_model/checkpoints",
            "log_dir": "results/best_model/logs",
            "run_id": f"best_model_{int(time.time())}",
            # Checkpoint saving - only save best for large experiments
            "save_only_best": True,
            "save_every_n_epochs": None,
        }
    )

    return config


def get_ensemble_configs(data_root, epochs=150):
    """
    Get multiple configurations for ensemble training.

    Returns:
        list: List of configurations for ensemble models
    """
    base_config = get_best_config_for_large_gpu(data_root, epochs)

    ensemble_configs = []

    # Model 1: DeepLabV3+ with Combined Loss
    config1 = base_config.copy()
    config1.update(
        {
            "model_type": "deeplabv3plus",
            "loss_type": "combined",
            "learning_rate": 2e-4,
            "run_id": f"ensemble_deeplabv3plus_{int(time.time())}",
            "checkpoint_dir": "results/ensemble/model1/checkpoints",
            "log_dir": "results/ensemble/model1/logs",
            "save_only_best": True,
        }
    )

    # Model 2: ImprovedUNet with Combined Loss
    config2 = base_config.copy()
    config2.update(
        {
            "model_type": "improved_unet",
            "loss_type": "combined",
            "learning_rate": 1.5e-4,
            "batch_size": 20,  # Can use larger batch for UNet
            "run_id": f"ensemble_improved_unet_{int(time.time())}",
            "checkpoint_dir": "results/ensemble/model2/checkpoints",
            "log_dir": "results/ensemble/model2/logs",
            "save_only_best": True,
        }
    )

    # Model 3: DeepLabV3+ with different augmentation
    config3 = base_config.copy()
    config3.update(
        {
            "model_type": "deeplabv3plus",
            "loss_type": "combined",
            "learning_rate": 1.8e-4,
            "use_cosine_scheduler": False,  # Different scheduler
            "run_id": f"ensemble_deeplabv3plus_alt_{int(time.time())}",
            "checkpoint_dir": "results/ensemble/model3/checkpoints",
            "log_dir": "results/ensemble/model3/logs",
            "save_only_best": True,
        }
    )

    ensemble_configs.extend([config1, config2, config3])
    return ensemble_configs


def train_single_best_model(data_root, epochs=200, use_cross_validation=True):
    """Train a single best model with optimal settings."""
    print("🏆 Training Single Best Model")
    print("=" * 50)

    config = get_best_config_for_large_gpu(data_root, epochs)

    # Print configuration
    print("📋 Optimized Configuration:")
    key_params = [
        "model_type",
        "loss_type",
        "batch_size",
        "img_height",
        "img_width",
        "learning_rate",
        "optimizer",
        "epochs",
    ]
    for param in key_params:
        print(f"  {param}: {config[param]}")

    # Create directories
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["log_dir"], exist_ok=True)

    # Note: For best model training, we'll use single training run instead of K-fold
    # to get the absolute best performance. K-fold is better for evaluation/comparison.
    if use_cross_validation:
        print(
            "\n🔄 Note: For best model training, using single run with train/val split"
        )
        print("   (K-fold cross-validation is better for model evaluation/comparison)")

    start_time = time.time()

    # Train model - use single training run for best performance
    final_miou = main_train_fold(
        fold_idx=0,
        train_indices=None,
        val_indices=None,
        full_dataset_instance_for_kfold=None,
        config=config,
    )

    end_time = time.time()
    training_time = end_time - start_time

    print("\n🎉 Best Model Training Completed!")
    print(f"Final MIoU: {final_miou:.4f}")
    print(f"Training time: {training_time / 3600:.1f} hours")

    return final_miou, config


def train_ensemble_models(data_root, epochs=150):
    """Train multiple models for ensemble."""
    print("🎯 Training Ensemble Models")
    print("=" * 50)

    configs = get_ensemble_configs(data_root, epochs)
    results = []

    for i, config in enumerate(configs, 1):
        print(f"\n🚀 Training Ensemble Model {i}/{len(configs)}")
        print(f"Model: {config['model_type']}, Loss: {config['loss_type']}")

        # Create directories
        os.makedirs(config["checkpoint_dir"], exist_ok=True)
        os.makedirs(config["log_dir"], exist_ok=True)

        start_time = time.time()

        try:
            final_miou = main_train_fold(
                fold_idx=0,
                train_indices=None,
                val_indices=None,
                full_dataset_instance_for_kfold=None,
                config=config,
            )

            end_time = time.time()
            training_time = end_time - start_time

            results.append(
                {
                    "model": f"ensemble_model_{i}",
                    "config": config,
                    "final_miou": final_miou,
                    "training_time": training_time,
                }
            )

            print(f"✅ Model {i} completed: MIoU = {final_miou:.4f}")

        except Exception as e:
            print(f"❌ Model {i} failed: {e}")
            results.append(
                {
                    "model": f"ensemble_model_{i}",
                    "config": config,
                    "final_miou": 0.0,
                    "training_time": 0.0,
                    "error": str(e),
                }
            )

    # Print ensemble summary
    print("\n📊 Ensemble Training Summary:")
    for result in results:
        if "error" not in result:
            print(f"  {result['model']}: MIoU = {result['final_miou']:.4f}")
        else:
            print(f"  {result['model']}: FAILED")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train the best possible model using large GPU memory"
    )
    parser.add_argument(
        "--data_root", type=str, required=True, help="Path to Cityscapes dataset"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Number of epochs for best model training",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["single", "ensemble", "both"],
        default="single",
        help="Training mode: single best model, ensemble, or both",
    )
    parser.add_argument(
        "--cross_validation",
        action="store_true",
        help="Use cross-validation for single model training",
    )

    args = parser.parse_args()

    print("🚀 Best Model Training Script")
    print("=" * 50)
    print(f"Data root: {args.data_root}")
    print(f"Epochs: {args.epochs}")
    print(f"Mode: {args.mode}")
    print("GPU Memory Available: ~140G")

    # Check GPU memory
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Detected GPU Memory: {gpu_memory:.1f}G")

    if args.mode in ["single", "both"]:
        print("\n" + "=" * 60)
        final_miou, config = train_single_best_model(
            args.data_root, args.epochs, args.cross_validation
        )

        # Visualize results
        history_path = os.path.join(config["log_dir"], "fold_0_history.json")
        if os.path.exists(history_path):
            history = load_training_history(history_path)
            if history:
                viz_dir = os.path.join("results", "best_model", "visualizations")
                plot_training_history(history, viz_dir, config["run_id"])
                print(f"📊 Training curves saved to {viz_dir}")

    if args.mode in ["ensemble", "both"]:
        print("\n" + "=" * 60)
        ensemble_results = train_ensemble_models(args.data_root, args.epochs - 50)

    print("\n🎉 All training completed!")
    print("\n📋 Next Steps for Report:")
    print("1. Run comprehensive ablation study")
    print("2. Evaluate models on test set")
    print("3. Generate visualization and analysis")
    print("4. Compare with baseline and state-of-the-art methods")


if __name__ == "__main__":
    main()
