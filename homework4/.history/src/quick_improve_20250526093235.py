#!/usr/bin/env python3
"""
Quick Performance Improvement Script

This script applies proven techniques to immediately improve your semantic segmentation performance:
1. Uses ImprovedUNet with attention and residual connections
2. Applies combined loss function (CE + Dice + Focal)
3. Enhanced data augmentation
4. Better learning rate scheduling
5. Gradient clipping and other training tricks

Usage:
    python quick_improve.py --data_root /path/to/cityscapes --epochs 50
"""

import argparse
import os
import time

import numpy as np
import torch
from sklearn.model_selection import KFold
from torchvision import transforms as T

from dataset import CityscapesDataset
from train import CONFIG as DEFAULT_CONFIG
from train import main_train_fold
from visualize import load_training_history, plot_training_history


def get_improved_config(data_root, epochs=50, batch_size=4):
    """
    Get an improved configuration with best practices applied.

    Args:
        data_root (str): Path to dataset
        epochs (int): Number of epochs
        batch_size (int): Batch size

    Returns:
        dict: Improved configuration
    """
    config = DEFAULT_CONFIG.copy()

    # Apply best practices
    config.update(
        {
            # Dataset
            "data_root": data_root,
            "epochs": epochs,
            "batch_size": batch_size,
            # Model: Use improved UNet with attention and residual connections
            "model_type": "improved_unet",
            # Loss: Use combined loss for better performance
            "loss_type": "combined",
            # Data augmentation: Enable for better generalization
            "use_data_augmentation": True,
            # Optimizer: AdamW with good default settings
            "optimizer": "adamw",
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,  # Slightly higher for better regularization
            # Learning rate scheduling: Use cosine annealing for better convergence
            "use_cosine_scheduler": True,
            # Training settings
            "lr_scheduler_patience": 7,  # More patience
            "lr_scheduler_factor": 0.5,  # Less aggressive reduction
            # Directories
            "checkpoint_dir": "results/improved_training/checkpoints",
            "log_dir": "results/improved_training/logs",
            # Run ID
            "run_id": f"improved_training_{int(time.time())}",
            # Checkpoint saving - only save best for quick experiments
            "save_only_best": True,
            "save_every_n_epochs": None,
        }
    )

    return config


def run_k_fold_training(config):
    """
    Run K-Fold cross-validation training.

    Args:
        config (dict): Training configuration with k_folds > 1

    Returns:
        list: List of MIoU scores from each fold
    """
    print(f"Starting {config['k_folds']}-fold Cross-Validation...")

    # Create base dataset for K-Fold
    kfold_image_transforms = T.Compose(
        [
            T.Resize(
                (config["img_height"], config["img_width"]),
                interpolation=T.InterpolationMode.BILINEAR,
            ),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    kfold_target_transforms = T.Compose(
        [
            T.Resize(
                (config["img_height"], config["img_width"]),
                interpolation=T.InterpolationMode.NEAREST,
            ),
        ]
    )

    try:
        full_dataset_for_kfold = CityscapesDataset(
            data_root=config["data_root"],
            split="train",  # Use 'train' split as K-Fold source
            image_transforms=kfold_image_transforms,
            target_transforms=kfold_target_transforms,
        )
        if len(full_dataset_for_kfold) == 0:
            raise ValueError(
                "K-Fold source dataset is empty. Check data_root and 'train' split."
            )
        all_sample_indices = list(range(len(full_dataset_for_kfold)))
    except Exception as e:
        print(f"Error creating dataset for K-Fold: {e}")
        return []

    kf = KFold(
        n_splits=config["k_folds"],
        shuffle=True,
        random_state=config["seed"],
    )
    fold_mious = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(all_sample_indices)):
        print(f"\n--- Quick Improve: Starting Fold {fold + 1}/{config['k_folds']} ---")

        # Create fold-specific config
        fold_config = config.copy()
        fold_config["checkpoint_dir"] = os.path.join(
            config["checkpoint_dir"], f"fold_{fold}"
        )
        fold_config["log_dir"] = os.path.join(config["log_dir"], f"fold_{fold}")

        # Create directories
        os.makedirs(fold_config["checkpoint_dir"], exist_ok=True)
        os.makedirs(fold_config["log_dir"], exist_ok=True)

        # Run training for this fold
        fold_best_miou = main_train_fold(
            fold,
            train_idx,
            val_idx,
            full_dataset_for_kfold,
            fold_config,
        )
        fold_mious.append(fold_best_miou)
        print(f"Fold {fold + 1} completed: MIoU = {fold_best_miou:.4f}")

    return fold_mious


def print_improvement_tips():
    """Print tips for further performance improvements."""
    print("\n" + "=" * 80)
    print("PERFORMANCE IMPROVEMENT TIPS")
    print("=" * 80)

    tips = [
        "1. **Data Quality**: Ensure your dataset is properly preprocessed and labels are correct",
        "2. **Image Resolution**: Try training with higher resolution (512x1024) if you have enough GPU memory",
        "3. **Batch Size**: Increase batch size if possible (8-16) for more stable gradients",
        "4. **Learning Rate**: Experiment with learning rates between 1e-5 and 5e-4",
        "5. **Training Time**: Train for more epochs (100-200) for better convergence",
        "6. **Cross-Validation**: Use 5-fold CV for more robust performance estimates",
        "7. **Ensemble**: Combine predictions from multiple models for better results",
        "8. **Post-processing**: Apply CRF (Conditional Random Fields) for smoother predictions",
        "9. **Class Weights**: Use class weights to handle class imbalance",
        "10. **Mixed Precision**: Use automatic mixed precision (AMP) for faster training",
    ]

    for tip in tips:
        print(tip)

    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Quick performance improvement for semantic segmentation"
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
        "--batch_size",
        type=int,
        default=4,
        help="Batch size (increase if you have more GPU memory)",
    )
    parser.add_argument(
        "--k_folds",
        type=int,
        default=1,
        help="Number of folds for cross-validation (1 for single run)",
    )

    args = parser.parse_args()

    print("🚀 Quick Performance Improvement Script")
    print("=" * 50)
    print(f"Data root: {args.data_root}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Cross-validation folds: {args.k_folds}")

    # Get improved configuration
    config = get_improved_config(args.data_root, args.epochs, args.batch_size)
    config["k_folds"] = args.k_folds

    print("\n📋 Applied Improvements:")
    improvements = [
        f"✓ Model: {config['model_type']} (with attention & residual connections)",
        f"✓ Loss: {config['loss_type']} (CE + Dice + Focal)",
        f"✓ Data Augmentation: {config['use_data_augmentation']}",
        f"✓ Optimizer: {config['optimizer']} with weight decay",
        f"✓ LR Scheduler: {'Cosine Annealing' if config['use_cosine_scheduler'] else 'ReduceLROnPlateau'}",
        "✓ Gradient Clipping: Enabled",
        "✓ Enhanced Visualization: Enabled",
    ]

    for improvement in improvements:
        print(improvement)

    # Set random seeds
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    if config["device"] == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed(config["seed"])

    # Create directories
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["log_dir"], exist_ok=True)

    print("\n🏃‍♂️ Starting training with improved configuration...")
    start_time = time.time()

    try:
        if config["k_folds"] > 1:
            # Run K-Fold cross-validation
            fold_mious = run_k_fold_training(config)

            if fold_mious:
                avg_miou = np.mean(fold_mious)
                std_miou = np.std(fold_mious)

                print("\n🎉 Cross-Validation Training completed!")
                print(f"MIoUs per fold: {[f'{m:.4f}' for m in fold_mious]}")
                print(f"Average MIoU: {avg_miou:.4f} +/- {std_miou:.4f}")
                final_miou = avg_miou
            else:
                print("❌ Cross-validation failed!")
                return
        else:
            # Run single training
            final_miou = main_train_fold(
                fold_idx=0,
                train_indices=None,
                val_indices=None,
                full_dataset_instance_for_kfold=None,
                config=config,
            )
            print("\n🎉 Training completed!")
            print(f"Final MIoU: {final_miou:.4f}")

        end_time = time.time()
        training_time = end_time - start_time
        print(
            f"Training time: {training_time:.1f} seconds ({training_time / 60:.1f} minutes)"
        )

        # Load and visualize training history
        if config["k_folds"] > 1:
            # For K-fold, visualize the first fold as an example
            history_path = os.path.join(
                config["log_dir"], "fold_0", "fold_0_history.json"
            )
        else:
            history_path = os.path.join(config["log_dir"], "fold_0_history.json")

        if os.path.exists(history_path):
            history = load_training_history(history_path)
            if history:
                viz_dir = os.path.join("results", "improved_training", "visualizations")
                plot_training_history(history, viz_dir, config["run_id"])
                print(f"📊 Training curves saved to {viz_dir}")

        # Performance analysis
        print("\n📈 Performance Analysis:")
        if final_miou > 0.6:
            print("🟢 Excellent performance! (MIoU > 0.6)")
        elif final_miou > 0.4:
            print("🟡 Good performance! (MIoU > 0.4)")
        elif final_miou > 0.2:
            print("🟠 Moderate performance (MIoU > 0.2) - consider training longer")
        else:
            print("🔴 Low performance (MIoU < 0.2) - check data and configuration")

        # Print improvement tips
        print_improvement_tips()

        # Suggest next steps
        print("🔄 NEXT STEPS:")
        print(
            "1. Run ablation study: python ablation_study.py --data_root your_data --epochs 20"
        )
        if config["k_folds"] > 1:
            print(
                "2. Visualize results: python main.py visualize-results --checkpoint_path results/improved_training/checkpoints/fold_0/fold_0_best.pth.tar"
            )
            print(
                "3. Evaluate on test set: python main.py evaluate --checkpoint_path results/improved_training/checkpoints/fold_0/fold_0_best.pth.tar"
            )
        else:
            print(
                "2. Visualize results: python main.py visualize-results --checkpoint_path results/improved_training/checkpoints/fold_0_best.pth.tar"
            )
            print(
                "3. Evaluate on test set: python main.py evaluate --checkpoint_path results/improved_training/checkpoints/fold_0_best.pth.tar"
            )

    except Exception as e:
        print(f"❌ Training failed: {e}")
        print("\n🔧 Troubleshooting tips:")
        print("1. Check if your dataset path is correct")
        print("2. Ensure you have enough GPU memory (reduce batch_size if needed)")
        print("3. Verify that all dependencies are installed")
        print("4. Check the error logs for more details")


if __name__ == "__main__":
    main()
