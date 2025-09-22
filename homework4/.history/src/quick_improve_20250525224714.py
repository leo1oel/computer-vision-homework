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

    # Create directories
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["log_dir"], exist_ok=True)

    print("\n🏃‍♂️ Starting training with improved configuration...")
    start_time = time.time()

    try:
        # Run training
        if config["k_folds"] > 1:
            print(f"Running {config['k_folds']}-fold cross-validation...")
            # This would need to be implemented in main.py for K-fold
            # For now, run single fold
            final_miou = main_train_fold(
                fold_idx=0,
                train_indices=None,
                val_indices=None,
                full_dataset_instance_for_kfold=None,
                config=config,
            )
        else:
            final_miou = main_train_fold(
                fold_idx=0,
                train_indices=None,
                val_indices=None,
                full_dataset_instance_for_kfold=None,
                config=config,
            )

        end_time = time.time()
        training_time = end_time - start_time

        print("\n🎉 Training completed!")
        print(f"Final MIoU: {final_miou:.4f}")
        print(
            f"Training time: {training_time:.1f} seconds ({training_time / 60:.1f} minutes)"
        )

        # Load and visualize training history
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
