#!/usr/bin/env python3
"""
Demo script to showcase visualization capabilities
Creates sample experiment data and generates visualizations
"""

import numpy as np

from experiment_logger import ExperimentLogger


def create_demo_experiment_data():
    """Create sample experiment data for demonstration"""

    # Create demo logger
    logger = ExperimentLogger("demo_experiment_20241225_120000")

    # Log sample hyperparameters
    hyperparams = {
        "dataset": "cityscapes",
        "model": "deeplabv3plus_mobilenet",
        "learning_rate": 0.1,
        "batch_size": 16,
        "crop_size": 768,
        "output_stride": 16,
        "cv_folds": 5,
        "total_iterations": 10000,
        "loss_type": "cross_entropy",
        "weight_decay": 1e-4,
        "lr_policy": "poly",
        "ablation_study": None,
        "ablation_params": None,
    }
    logger.log_hyperparameters(hyperparams)

    # Generate sample training curves
    print("📊 Generating sample training curves...")
    iterations = np.arange(0, 10000, 100)

    for i, iteration in enumerate(iterations):
        # Simulate decreasing loss with some noise
        loss = 2.0 * np.exp(-iteration / 3000) + 0.1 + 0.05 * np.random.randn()

        # Simulate increasing validation mIoU
        val_miou = (
            0.6 + 0.15 * (1 - np.exp(-iteration / 2000)) + 0.02 * np.random.randn()
        )
        val_miou = max(0, min(1, val_miou))  # Clamp between 0 and 1

        # Simulate validation accuracy
        val_acc = (
            0.75 + 0.2 * (1 - np.exp(-iteration / 2500)) + 0.015 * np.random.randn()
        )
        val_acc = max(0, min(1, val_acc))

        # Simulate learning rate decay
        lr = 0.1 * (1 - iteration / 10000) ** 0.9

        # Log metrics for different folds
        fold = i % 5
        logger.log_metrics(
            iteration,
            {
                "loss": loss,
                "val_miou": val_miou,
                "val_acc": val_acc,
                "learning_rate": lr,
            },
            fold=fold,
        )

    # Generate sample fold results
    print("📈 Generating sample fold results...")
    for fold in range(5):
        # Simulate fold results with some variation
        base_miou = 0.72 + 0.02 * np.random.randn()
        base_acc = 0.88 + 0.015 * np.random.randn()
        training_time = 3600 + 300 * np.random.randn()  # ~1 hour with variation

        fold_result = {
            "best_miou": base_miou,
            "final_scores": {
                "Mean IoU": base_miou,
                "Overall Acc": base_acc,
                "Class IoU": {
                    f"class_{i}": base_miou + 0.1 * np.random.randn() for i in range(19)
                },
            },
            "training_time": training_time,
        }

        logger.log_fold_result(fold, fold_result)

    return logger


def create_multiple_demo_experiments():
    """Create multiple demo experiments for comparison"""

    experiments = []

    # Baseline experiment
    print("🔬 Creating baseline experiment...")
    baseline_logger = ExperimentLogger("baseline_20241225_120000")
    baseline_hyperparams = {
        "dataset": "cityscapes",
        "model": "deeplabv3plus_mobilenet",
        "learning_rate": 0.1,
        "batch_size": 16,
        "ablation_study": None,
    }
    baseline_logger.log_hyperparameters(baseline_hyperparams)

    # Generate baseline results
    for fold in range(3):
        fold_result = {
            "best_miou": 0.72 + 0.01 * np.random.randn(),
            "final_scores": {
                "Mean IoU": 0.72 + 0.01 * np.random.randn(),
                "Overall Acc": 0.88 + 0.01 * np.random.randn(),
            },
            "training_time": 3600,
        }
        baseline_logger.log_fold_result(fold, fold_result)

    experiments.append(baseline_logger)

    # Learning rate ablation
    print("📚 Creating learning rate ablation experiments...")
    for lr in [0.05, 0.2]:
        lr_logger = ExperimentLogger(f"learning_rate_{lr}_20241225_120000")
        lr_hyperparams = {
            "dataset": "cityscapes",
            "model": "deeplabv3plus_mobilenet",
            "learning_rate": lr,
            "batch_size": 16,
            "ablation_study": "learning_rate",
        }
        lr_logger.log_hyperparameters(lr_hyperparams)

        # Simulate different performance based on learning rate
        if lr == 0.05:
            base_performance = 0.70  # Lower LR, slightly worse
        else:
            base_performance = 0.68  # Higher LR, worse due to instability

        for fold in range(3):
            fold_result = {
                "best_miou": base_performance + 0.01 * np.random.randn(),
                "final_scores": {
                    "Mean IoU": base_performance + 0.01 * np.random.randn(),
                    "Overall Acc": 0.85 + 0.01 * np.random.randn(),
                },
                "training_time": 3600,
            }
            lr_logger.log_fold_result(fold, fold_result)

        experiments.append(lr_logger)

    # Data augmentation ablation
    print("🎨 Creating data augmentation ablation experiment...")
    aug_logger = ExperimentLogger("data_augmentation_20241225_120000")
    aug_hyperparams = {
        "dataset": "cityscapes",
        "model": "deeplabv3plus_mobilenet",
        "learning_rate": 0.1,
        "batch_size": 16,
        "ablation_study": "data_augmentation",
    }
    aug_logger.log_hyperparameters(aug_hyperparams)

    # Data augmentation typically helps
    for fold in range(3):
        fold_result = {
            "best_miou": 0.74 + 0.01 * np.random.randn(),  # Better with augmentation
            "final_scores": {
                "Mean IoU": 0.74 + 0.01 * np.random.randn(),
                "Overall Acc": 0.90 + 0.01 * np.random.randn(),
            },
            "training_time": 3800,  # Slightly longer due to augmentation
        }
        aug_logger.log_fold_result(fold, fold_result)

    experiments.append(aug_logger)

    return experiments


def main():
    print("🎭 Creating Demo Visualization Data")
    print("=" * 50)

    # Create main demo experiment
    main_logger = create_demo_experiment_data()

    # Generate visualizations for main experiment
    print("📊 Generating training curves...")
    main_logger.plot_training_curves()

    print("📈 Generating cross-validation results...")
    main_logger.plot_cross_validation_results()

    print("📄 Generating experiment report...")
    main_logger.generate_experiment_report()

    print("💾 Saving final results...")
    main_logger.save_final_results()

    # Create multiple experiments for comparison
    print("\n🔬 Creating Multiple Experiments for Comparison...")
    experiments = create_multiple_demo_experiments()

    # Save all experiment results
    for exp_logger in experiments:
        exp_logger.save_final_results()

    print("\n✅ Demo data created successfully!")
    print("\nGenerated experiments:")
    print("- experiments/demo_experiment_20241225_120000/")
    print("- experiments/baseline_20241225_120000/")
    print("- experiments/learning_rate_0.05_20241225_120000/")
    print("- experiments/learning_rate_0.2_20241225_120000/")
    print("- experiments/data_augmentation_20241225_120000/")

    print("\nTo analyze all experiments, run:")
    print("python3 analyze_experiments.py")

    print("\nTo view individual experiment reports, check:")
    print("experiments/*/experiment_report.md")


if __name__ == "__main__":
    main()
