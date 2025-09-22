#!/usr/bin/env python3
"""
Ablation Study Script for Semantic Segmentation

This script runs systematic experiments to compare different:
- Model architectures (UNet, ImprovedUNet, DeepLabV3+)
- Loss functions (CrossEntropy, Focal, Dice, Combined)
- Data augmentation strategies
- Optimization techniques

Usage:
    python ablation_study.py --data_root /path/to/cityscapes --epochs 20
"""

import argparse
import json
import os
import time

from train import CONFIG as DEFAULT_CONFIG
from train import main_train_fold
from visualize import load_training_history, plot_ablation_study


def run_ablation_study(base_config, ablation_configs, data_root, epochs=20):
    """
    Run ablation study with different configurations.

    Args:
        base_config (dict): Base configuration
        ablation_configs (list): List of configuration modifications
        data_root (str): Path to dataset
        epochs (int): Number of epochs to train

    Returns:
        dict: Results from all experiments
    """
    results = {}

    for i, config_mod in enumerate(ablation_configs):
        print(f"\n{'=' * 60}")
        print(f"Running Experiment {i + 1}/{len(ablation_configs)}")
        print(f"Configuration: {config_mod['name']}")
        print(f"{'=' * 60}")

        # Create experiment config
        experiment_config = base_config.copy()
        experiment_config.update(config_mod["config"])
        experiment_config["data_root"] = data_root
        experiment_config["epochs"] = epochs
        experiment_config["run_id"] = (
            f"ablation_{config_mod['name']}_{int(time.time())}"
        )

        # Create experiment directories
        exp_checkpoint_dir = os.path.join(
            "results", "ablation_study", "checkpoints", config_mod["name"]
        )
        exp_log_dir = os.path.join(
            "results", "ablation_study", "logs", config_mod["name"]
        )
        os.makedirs(exp_checkpoint_dir, exist_ok=True)
        os.makedirs(exp_log_dir, exist_ok=True)

        experiment_config["checkpoint_dir"] = exp_checkpoint_dir
        experiment_config["log_dir"] = exp_log_dir

        print(f"Experiment config: {experiment_config}")

        try:
            # Run training (single fold for ablation studies)
            start_time = time.time()
            final_miou = main_train_fold(
                fold_idx=0,
                train_indices=None,
                val_indices=None,
                full_dataset_instance_for_kfold=None,
                config=experiment_config,
            )
            end_time = time.time()

            # Load training history
            history_path = os.path.join(exp_log_dir, "fold_0_history.json")
            history = load_training_history(history_path)

            results[config_mod["name"]] = {
                "final_miou": final_miou,
                "training_time": end_time - start_time,
                "config": experiment_config,
                "history": history,
            }

            print(
                f"Experiment completed. Final MIoU: {final_miou:.4f}, Time: {end_time - start_time:.1f}s"
            )

        except Exception as e:
            print(f"Experiment failed: {e}")
            results[config_mod["name"]] = {
                "final_miou": 0.0,
                "training_time": 0.0,
                "config": experiment_config,
                "history": None,
                "error": str(e),
            }

    return results


def define_ablation_experiments():
    """
    Define different ablation study experiments.

    Returns:
        list: List of experiment configurations
    """
    experiments = []

    # 1. Model Architecture Ablation
    model_experiments = [
        {
            "name": "baseline_unet",
            "config": {
                "model_type": "unet",
                "loss_type": "ce",
                "use_data_augmentation": False,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "improved_unet",
            "config": {
                "model_type": "improved_unet",
                "loss_type": "ce",
                "use_data_augmentation": False,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "deeplabv3plus",
            "config": {
                "model_type": "deeplabv3plus",
                "loss_type": "ce",
                "use_data_augmentation": False,
                "learning_rate": 1e-4,
                "batch_size": 2,  # Smaller batch size for larger model
            },
        },
    ]

    # 2. Loss Function Ablation
    loss_experiments = [
        {
            "name": "unet_ce_loss",
            "config": {
                "model_type": "unet",
                "loss_type": "ce",
                "use_data_augmentation": True,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "unet_focal_loss",
            "config": {
                "model_type": "unet",
                "loss_type": "focal",
                "use_data_augmentation": True,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "unet_dice_loss",
            "config": {
                "model_type": "unet",
                "loss_type": "dice",
                "use_data_augmentation": True,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "unet_combined_loss",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": True,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
    ]

    # 3. Data Augmentation Ablation
    augmentation_experiments = [
        {
            "name": "unet_no_augmentation",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": False,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "unet_with_augmentation",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": True,
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
    ]

    # 4. Optimizer and Learning Rate Ablation
    optimizer_experiments = [
        {
            "name": "unet_adam",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": True,
                "optimizer": "adam",
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "unet_adamw",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": True,
                "optimizer": "adamw",
                "learning_rate": 1e-4,
                "batch_size": 4,
            },
        },
        {
            "name": "unet_sgd",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": True,
                "optimizer": "sgd",
                "learning_rate": 1e-3,  # Higher LR for SGD
                "batch_size": 4,
            },
        },
    ]

    # 5. Learning Rate Scheduler Ablation
    scheduler_experiments = [
        {
            "name": "unet_plateau_scheduler",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": True,
                "optimizer": "adamw",
                "learning_rate": 1e-4,
                "use_cosine_scheduler": False,
                "batch_size": 4,
            },
        },
        {
            "name": "unet_cosine_scheduler",
            "config": {
                "model_type": "unet",
                "loss_type": "combined",
                "use_data_augmentation": True,
                "optimizer": "adamw",
                "learning_rate": 1e-4,
                "use_cosine_scheduler": True,
                "batch_size": 4,
            },
        },
    ]

    # Combine all experiments
    all_experiments = (
        model_experiments
        + loss_experiments
        + augmentation_experiments
        + optimizer_experiments
        + scheduler_experiments
    )

    return all_experiments


def save_ablation_results(results, save_path):
    """
    Save ablation study results to JSON file.

    Args:
        results (dict): Ablation study results
        save_path (str): Path to save results
    """
    # Prepare results for JSON serialization
    serializable_results = {}
    for name, result in results.items():
        serializable_result = {
            "final_miou": result["final_miou"],
            "training_time": result["training_time"],
            "config": result["config"],
        }
        if "error" in result:
            serializable_result["error"] = result["error"]

        serializable_results[name] = serializable_result

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(serializable_results, f, indent=2)

    print(f"Ablation study results saved to {save_path}")


def print_ablation_summary(results):
    """
    Print a summary of ablation study results.

    Args:
        results (dict): Ablation study results
    """
    print(f"\n{'=' * 80}")
    print("ABLATION STUDY SUMMARY")
    print(f"{'=' * 80}")

    # Sort results by MIoU
    sorted_results = sorted(
        results.items(), key=lambda x: x[1]["final_miou"], reverse=True
    )

    print(f"{'Rank':<4} {'Experiment':<25} {'MIoU':<8} {'Time (s)':<10} {'Status'}")
    print(f"{'-' * 60}")

    for i, (name, result) in enumerate(sorted_results, 1):
        status = "✓" if "error" not in result else "✗"
        time_str = (
            f"{result['training_time']:.1f}" if result["training_time"] > 0 else "N/A"
        )
        print(f"{i:<4} {name:<25} {result['final_miou']:.4f}   {time_str:<10} {status}")

    # Best performing experiment
    if sorted_results:
        best_name, best_result = sorted_results[0]
        print(f"\nBest performing configuration: {best_name}")
        print(f"Best MIoU: {best_result['final_miou']:.4f}")
        print(f"Training time: {best_result['training_time']:.1f}s")

        # Print best config
        print("\nBest configuration details:")
        for key, value in best_result["config"].items():
            if key in [
                "model_type",
                "loss_type",
                "optimizer",
                "learning_rate",
                "batch_size",
                "use_data_augmentation",
            ]:
                print(f"  {key}: {value}")


def main():
    parser = argparse.ArgumentParser(
        description="Run ablation study for semantic segmentation"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="dummy_cityscapes_data",
        help="Path to Cityscapes dataset",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of epochs to train each experiment",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        choices=["model", "loss", "augmentation", "optimizer", "scheduler", "all"],
        default=["all"],
        help="Which ablation experiments to run",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="results/ablation_study",
        help="Directory to save results",
    )

    args = parser.parse_args()

    print("Starting Ablation Study for Semantic Segmentation")
    print(f"Data root: {args.data_root}")
    print(f"Epochs per experiment: {args.epochs}")
    print(f"Experiments: {args.experiments}")

    # Get base configuration
    base_config = DEFAULT_CONFIG.copy()

    # Define experiments
    all_experiments = define_ablation_experiments()

    # Filter experiments based on user selection
    if "all" not in args.experiments:
        filtered_experiments = []
        for exp in all_experiments:
            for exp_type in args.experiments:
                if exp_type in exp["name"]:
                    filtered_experiments.append(exp)
                    break
        experiments_to_run = filtered_experiments
    else:
        experiments_to_run = all_experiments

    print(f"Running {len(experiments_to_run)} experiments...")

    # Run ablation study
    results = run_ablation_study(
        base_config=base_config,
        ablation_configs=experiments_to_run,
        data_root=args.data_root,
        epochs=args.epochs,
    )

    # Save results
    results_path = os.path.join(args.save_dir, "ablation_results.json")
    save_ablation_results(results, results_path)

    # Print summary
    print_ablation_summary(results)

    # Create visualization
    viz_dir = os.path.join(args.save_dir, "visualizations")
    plot_ablation_study(results, viz_dir, "comprehensive_ablation_study")

    print(f"\nAblation study completed! Results saved in {args.save_dir}")


if __name__ == "__main__":
    main()
