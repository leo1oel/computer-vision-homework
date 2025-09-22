#!/usr/bin/env python3
"""
Comprehensive Ablation Study for Academic Reporting

This script runs extensive ablation studies optimized for large GPU memory,
providing detailed analysis suitable for academic papers and reports.

Usage:
    python comprehensive_ablation.py --data_root /path/to/cityscapes --epochs 100
"""

import argparse
import json
import os
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train import CONFIG as DEFAULT_CONFIG
from train import main_train_fold
from visualize import load_training_history


def get_base_config_for_ablation(data_root, epochs=100):
    """Get base configuration optimized for ablation studies."""
    config = DEFAULT_CONFIG.copy()
    config.update(
        {
            "data_root": data_root,
            "epochs": epochs,
            "img_height": 512,  # Higher resolution for better results
            "img_width": 1024,
            "batch_size": 12,  # Large batch size for stable training
            "num_workers": 8,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            # Only save best checkpoint for ablation studies to save disk space
            "save_only_best": True,
            "save_every_n_epochs": None,
        }
    )
    return config


def define_comprehensive_ablation_experiments():
    """
    Define comprehensive ablation study experiments for academic reporting.

    Returns:
        dict: Dictionary of experiment categories and configurations
    """
    experiments = {
        "architecture": [
            {
                "name": "baseline_unet",
                "config": {
                    "model_type": "unet",
                    "loss_type": "ce",
                    "use_data_augmentation": False,
                    "optimizer": "adam",
                    "batch_size": 12,
                },
                "description": "Baseline U-Net with CrossEntropy loss",
            },
            {
                "name": "improved_unet_residual",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "ce",
                    "use_data_augmentation": False,
                    "optimizer": "adam",
                    "batch_size": 12,
                },
                "description": "U-Net with residual connections and attention gates",
            },
            {
                "name": "deeplabv3plus",
                "config": {
                    "model_type": "deeplabv3plus",
                    "loss_type": "ce",
                    "use_data_augmentation": False,
                    "optimizer": "adam",
                    "batch_size": 8,  # Smaller batch for larger model
                },
                "description": "DeepLabV3+ with ASPP",
            },
        ],
        "loss_functions": [
            {
                "name": "crossentropy_loss",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "ce",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 12,
                },
                "description": "Standard CrossEntropy loss",
            },
            {
                "name": "focal_loss",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "focal",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 12,
                },
                "description": "Focal loss for class imbalance",
            },
            {
                "name": "dice_loss",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "dice",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 12,
                },
                "description": "Dice loss for boundary preservation",
            },
            {
                "name": "combined_loss",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 12,
                },
                "description": "Combined CE + Dice + Focal loss",
            },
        ],
        "data_augmentation": [
            {
                "name": "no_augmentation",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": False,
                    "optimizer": "adamw",
                    "batch_size": 12,
                },
                "description": "No data augmentation",
            },
            {
                "name": "standard_augmentation",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 12,
                },
                "description": "ColorJitter + standard augmentation",
            },
        ],
        "optimization": [
            {
                "name": "adam_optimizer",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adam",
                    "learning_rate": 1e-4,
                    "batch_size": 12,
                },
                "description": "Adam optimizer",
            },
            {
                "name": "adamw_optimizer",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "learning_rate": 1e-4,
                    "batch_size": 12,
                },
                "description": "AdamW optimizer with weight decay",
            },
            {
                "name": "sgd_optimizer",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "sgd",
                    "learning_rate": 1e-3,  # Higher LR for SGD
                    "batch_size": 12,
                },
                "description": "SGD with momentum",
            },
        ],
        "learning_rate": [
            {
                "name": "lr_1e5",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "learning_rate": 1e-5,
                    "batch_size": 12,
                },
                "description": "Learning rate 1e-5",
            },
            {
                "name": "lr_1e4",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "learning_rate": 1e-4,
                    "batch_size": 12,
                },
                "description": "Learning rate 1e-4",
            },
            {
                "name": "lr_5e4",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "learning_rate": 5e-4,
                    "batch_size": 12,
                },
                "description": "Learning rate 5e-4",
            },
        ],
        "batch_size": [
            {
                "name": "batch_4",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 4,
                },
                "description": "Batch size 4",
            },
            {
                "name": "batch_8",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 8,
                },
                "description": "Batch size 8",
            },
            {
                "name": "batch_16",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 16,
                },
                "description": "Batch size 16",
            },
            {
                "name": "batch_24",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "batch_size": 24,
                },
                "description": "Batch size 24 (large GPU)",
            },
        ],
        "resolution": [
            {
                "name": "res_256x512",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "img_height": 256,
                    "img_width": 512,
                    "batch_size": 16,
                },
                "description": "Resolution 256x512",
            },
            {
                "name": "res_512x1024",
                "config": {
                    "model_type": "improved_unet",
                    "loss_type": "combined",
                    "use_data_augmentation": True,
                    "optimizer": "adamw",
                    "img_height": 512,
                    "img_width": 1024,
                    "batch_size": 12,
                },
                "description": "Resolution 512x1024",
            },
        ],
    }

    return experiments


def run_comprehensive_ablation(base_config, experiments_dict, data_root, epochs=100):
    """
    Run comprehensive ablation study with detailed tracking.

    Args:
        base_config (dict): Base configuration
        experiments_dict (dict): Dictionary of experiment categories
        data_root (str): Path to dataset
        epochs (int): Number of epochs

    Returns:
        dict: Comprehensive results with statistics
    """
    all_results = {}
    category_results = defaultdict(list)

    total_experiments = sum(len(exps) for exps in experiments_dict.values())
    current_exp = 0

    for category, experiments in experiments_dict.items():
        print(f"\n{'=' * 80}")
        print(f"RUNNING {category.upper()} ABLATION STUDY")
        print(f"{'=' * 80}")

        category_results[category] = []

        for exp in experiments:
            current_exp += 1
            print(f"\n🔬 Experiment {current_exp}/{total_experiments}: {exp['name']}")
            print(f"📝 Description: {exp['description']}")

            # Create experiment config
            experiment_config = base_config.copy()
            experiment_config.update(exp["config"])
            experiment_config["data_root"] = data_root
            experiment_config["epochs"] = epochs
            experiment_config["run_id"] = (
                f"ablation_{category}_{exp['name']}_{int(time.time())}"
            )

            # Create experiment directories
            exp_checkpoint_dir = os.path.join(
                "results",
                "comprehensive_ablation",
                category,
                exp["name"],
                "checkpoints",
            )
            exp_log_dir = os.path.join(
                "results", "comprehensive_ablation", category, exp["name"], "logs"
            )
            os.makedirs(exp_checkpoint_dir, exist_ok=True)
            os.makedirs(exp_log_dir, exist_ok=True)

            experiment_config["checkpoint_dir"] = exp_checkpoint_dir
            experiment_config["log_dir"] = exp_log_dir

            # Print key parameters
            key_params = [
                "model_type",
                "loss_type",
                "batch_size",
                "learning_rate",
                "optimizer",
            ]
            print("📋 Key Parameters:")
            for param in key_params:
                if param in experiment_config:
                    print(f"  {param}: {experiment_config[param]}")

            try:
                start_time = time.time()

                # Run training (single fold for ablation studies)
                final_miou = main_train_fold(
                    fold_idx=0,
                    train_indices=None,
                    val_indices=None,
                    full_dataset_instance_for_kfold=None,
                    config=experiment_config,
                )

                end_time = time.time()
                training_time = end_time - start_time

                # Load training history for detailed analysis
                history_path = os.path.join(exp_log_dir, "fold_0_history.json")
                history = load_training_history(history_path)

                # Calculate additional metrics
                convergence_epoch = None
                best_val_loss = float("inf")
                if history and "val_loss" in history:
                    val_losses = history["val_loss"]
                    best_val_loss = min(val_losses)
                    # Find convergence epoch (when loss stops improving significantly)
                    for i in range(10, len(val_losses)):
                        recent_improvement = min(val_losses[i - 10 : i]) - val_losses[i]
                        if recent_improvement < 0.001:  # Threshold for convergence
                            convergence_epoch = i
                            break

                result = {
                    "category": category,
                    "name": exp["name"],
                    "description": exp["description"],
                    "final_miou": final_miou,
                    "best_val_loss": best_val_loss,
                    "training_time": training_time,
                    "convergence_epoch": convergence_epoch,
                    "config": experiment_config,
                    "history": history,
                }

                all_results[f"{category}_{exp['name']}"] = result
                category_results[category].append(result)

                print(
                    f"✅ Completed: MIoU = {final_miou:.4f}, Time = {training_time / 60:.1f}min"
                )

            except Exception as e:
                print(f"❌ Failed: {e}")
                result = {
                    "category": category,
                    "name": exp["name"],
                    "description": exp["description"],
                    "final_miou": 0.0,
                    "best_val_loss": float("inf"),
                    "training_time": 0.0,
                    "convergence_epoch": None,
                    "config": experiment_config,
                    "history": None,
                    "error": str(e),
                }
                all_results[f"{category}_{exp['name']}"] = result
                category_results[category].append(result)

    return all_results, category_results


def generate_comprehensive_analysis(all_results, category_results, save_dir):
    """Generate comprehensive analysis and visualizations for academic reporting."""
    os.makedirs(save_dir, exist_ok=True)

    # 1. Overall summary table
    print("\n" + "=" * 80)
    print("COMPREHENSIVE ABLATION STUDY RESULTS")
    print("=" * 80)

    # Create summary DataFrame
    summary_data = []
    for result in all_results.values():
        if "error" not in result:
            summary_data.append(
                {
                    "Category": result["category"],
                    "Experiment": result["name"],
                    "Description": result["description"],
                    "MIoU": result["final_miou"],
                    "Val Loss": result["best_val_loss"],
                    "Training Time (min)": result["training_time"] / 60,
                    "Convergence Epoch": result["convergence_epoch"] or "N/A",
                }
            )

    df = pd.DataFrame(summary_data)

    # Save summary table
    summary_path = os.path.join(save_dir, "ablation_summary.csv")
    df.to_csv(summary_path, index=False)
    print(f"📊 Summary table saved to {summary_path}")

    # 2. Category-wise analysis
    for category, results in category_results.items():
        valid_results = [r for r in results if "error" not in r]
        if not valid_results:
            continue

        print(f"\n📈 {category.upper()} ANALYSIS:")

        # Sort by MIoU
        valid_results.sort(key=lambda x: x["final_miou"], reverse=True)

        best_result = valid_results[0]
        worst_result = valid_results[-1]

        print(f"  Best: {best_result['name']} (MIoU: {best_result['final_miou']:.4f})")
        print(
            f"  Worst: {worst_result['name']} (MIoU: {worst_result['final_miou']:.4f})"
        )
        print(
            f"  Improvement: {(best_result['final_miou'] - worst_result['final_miou']):.4f}"
        )

        # Create category-specific visualization
        create_category_visualization(category, valid_results, save_dir)

    # 3. Cross-category comparison
    create_cross_category_analysis(category_results, save_dir)

    # 4. Generate academic report
    generate_academic_report(all_results, category_results, save_dir)


def create_category_visualization(category, results, save_dir):
    """Create visualization for a specific category."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"{category.title()} Ablation Study", fontsize=16)

    names = [r["name"] for r in results]
    mious = [r["final_miou"] for r in results]
    times = [r["training_time"] / 60 for r in results]

    # MIoU comparison
    bars = axes[0, 0].bar(names, mious, alpha=0.7)
    axes[0, 0].set_title("MIoU Comparison")
    axes[0, 0].set_ylabel("MIoU")
    axes[0, 0].tick_params(axis="x", rotation=45)

    # Color bars by performance
    max_miou = max(mious)
    for bar, miou in zip(bars, mious):
        if miou == max_miou:
            bar.set_color("gold")
        elif miou > max_miou * 0.95:
            bar.set_color("green")
        else:
            bar.set_color("lightblue")

    # Training time comparison
    axes[0, 1].bar(names, times, alpha=0.7, color="orange")
    axes[0, 1].set_title("Training Time Comparison")
    axes[0, 1].set_ylabel("Time (minutes)")
    axes[0, 1].tick_params(axis="x", rotation=45)

    # Training curves comparison
    for result in results:
        if result["history"] and "val_miou" in result["history"]:
            epochs = range(1, len(result["history"]["val_miou"]) + 1)
            axes[1, 0].plot(
                epochs, result["history"]["val_miou"], label=result["name"], linewidth=2
            )

    axes[1, 0].set_title("Validation MIoU Curves")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("MIoU")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Performance vs Time scatter
    axes[1, 1].scatter(times, mious, s=100, alpha=0.7)
    for i, name in enumerate(names):
        axes[1, 1].annotate(
            name,
            (times[i], mious[i]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    axes[1, 1].set_title("Performance vs Training Time")
    axes[1, 1].set_xlabel("Training Time (minutes)")
    axes[1, 1].set_ylabel("MIoU")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{category}_analysis.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  📊 {category} visualization saved to {save_path}")


def create_cross_category_analysis(category_results, save_dir):
    """Create cross-category analysis visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Cross-Category Ablation Analysis", fontsize=16)

    # Collect data for cross-category analysis
    category_best_mious = {}
    category_improvements = {}

    for category, results in category_results.items():
        valid_results = [r for r in results if "error" not in r]
        if valid_results:
            mious = [r["final_miou"] for r in valid_results]
            category_best_mious[category] = max(mious)
            category_improvements[category] = max(mious) - min(mious)

    # Best MIoU per category
    categories = list(category_best_mious.keys())
    best_mious = list(category_best_mious.values())

    axes[0, 0].bar(categories, best_mious, alpha=0.7, color="skyblue")
    axes[0, 0].set_title("Best MIoU per Category")
    axes[0, 0].set_ylabel("Best MIoU")
    axes[0, 0].tick_params(axis="x", rotation=45)

    # Improvement potential per category
    improvements = list(category_improvements.values())
    axes[0, 1].bar(categories, improvements, alpha=0.7, color="lightcoral")
    axes[0, 1].set_title("Improvement Potential per Category")
    axes[0, 1].set_ylabel("MIoU Improvement")
    axes[0, 1].tick_params(axis="x", rotation=45)

    # Overall ranking
    all_valid_results = []
    for results in category_results.values():
        all_valid_results.extend([r for r in results if "error" not in r])

    all_valid_results.sort(key=lambda x: x["final_miou"], reverse=True)
    top_10 = all_valid_results[:10]

    top_names = [f"{r['category']}_{r['name']}" for r in top_10]
    top_mious = [r["final_miou"] for r in top_10]

    axes[1, 0].barh(range(len(top_names)), top_mious, alpha=0.7)
    axes[1, 0].set_yticks(range(len(top_names)))
    axes[1, 0].set_yticklabels(top_names, fontsize=8)
    axes[1, 0].set_title("Top 10 Configurations")
    axes[1, 0].set_xlabel("MIoU")

    # Category impact analysis
    category_impacts = []
    for category in categories:
        results = [r for r in category_results[category] if "error" not in r]
        if len(results) > 1:
            mious = [r["final_miou"] for r in results]
            impact = (
                (max(mious) - min(mious)) / min(mious) * 100
            )  # Percentage improvement
            category_impacts.append(impact)
        else:
            category_impacts.append(0)

    axes[1, 1].bar(categories, category_impacts, alpha=0.7, color="gold")
    axes[1, 1].set_title("Category Impact (% Improvement)")
    axes[1, 1].set_ylabel("Relative Improvement (%)")
    axes[1, 1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "cross_category_analysis.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Cross-category analysis saved to {save_path}")


def generate_academic_report(all_results, category_results, save_dir):
    """Generate academic report with detailed analysis."""
    report_path = os.path.join(save_dir, "ablation_study_report.md")

    with open(report_path, "w") as f:
        f.write("# Comprehensive Ablation Study Report\n\n")
        f.write("## Executive Summary\n\n")

        # Overall statistics
        total_experiments = len(all_results)
        successful_experiments = len(
            [r for r in all_results.values() if "error" not in r]
        )

        f.write(f"- Total experiments conducted: {total_experiments}\n")
        f.write(f"- Successful experiments: {successful_experiments}\n")
        f.write(
            f"- Success rate: {successful_experiments / total_experiments * 100:.1f}%\n\n"
        )

        # Best overall result
        valid_results = [r for r in all_results.values() if "error" not in r]
        if valid_results:
            best_result = max(valid_results, key=lambda x: x["final_miou"])
            f.write(f"- Best overall MIoU: {best_result['final_miou']:.4f}\n")
            f.write(
                f"- Best configuration: {best_result['category']}_{best_result['name']}\n\n"
            )

        # Category-wise analysis
        f.write("## Category-wise Analysis\n\n")

        for category, results in category_results.items():
            valid_results = [r for r in results if "error" not in r]
            if not valid_results:
                continue

            f.write(f"### {category.title()}\n\n")

            # Sort by performance
            valid_results.sort(key=lambda x: x["final_miou"], reverse=True)

            f.write("| Rank | Configuration | MIoU | Description |\n")
            f.write("|------|---------------|------|-------------|\n")

            for i, result in enumerate(valid_results, 1):
                f.write(
                    f"| {i} | {result['name']} | {result['final_miou']:.4f} | {result['description']} |\n"
                )

            f.write("\n")

            # Key insights
            best = valid_results[0]
            worst = valid_results[-1]
            improvement = best["final_miou"] - worst["final_miou"]

            f.write("**Key Insights:**\n")
            f.write(
                f"- Best performing: {best['name']} (MIoU: {best['final_miou']:.4f})\n"
            )
            f.write(
                f"- Worst performing: {worst['name']} (MIoU: {worst['final_miou']:.4f})\n"
            )
            f.write(
                f"- Maximum improvement: {improvement:.4f} ({improvement / worst['final_miou'] * 100:.1f}%)\n\n"
            )

        # Recommendations
        f.write("## Recommendations for Best Performance\n\n")

        # Find best configuration from each category
        recommendations = {}
        for category, results in category_results.items():
            valid_results = [r for r in results if "error" not in r]
            if valid_results:
                best = max(valid_results, key=lambda x: x["final_miou"])
                recommendations[category] = best

        f.write(
            "Based on the ablation study results, the following configuration is recommended:\n\n"
        )

        for category, best_result in recommendations.items():
            f.write(
                f"- **{category.title()}**: {best_result['name']} (MIoU: {best_result['final_miou']:.4f})\n"
            )

        f.write("\n## Detailed Configuration\n\n")
        f.write("```python\n")
        f.write("RECOMMENDED_CONFIG = {\n")

        # Combine best configurations
        if recommendations:
            sample_config = list(recommendations.values())[0]["config"]
            for key, value in sample_config.items():
                if key in [
                    "model_type",
                    "loss_type",
                    "optimizer",
                    "learning_rate",
                    "batch_size",
                    "use_data_augmentation",
                    "img_height",
                    "img_width",
                ]:
                    f.write(f"    '{key}': {repr(value)},\n")

        f.write("}\n")
        f.write("```\n\n")

        f.write("## Statistical Analysis\n\n")

        # Calculate statistics
        all_mious = [r["final_miou"] for r in valid_results]
        f.write(f"- Mean MIoU: {np.mean(all_mious):.4f} ± {np.std(all_mious):.4f}\n")
        f.write(f"- Median MIoU: {np.median(all_mious):.4f}\n")
        f.write(f"- Range: {np.min(all_mious):.4f} - {np.max(all_mious):.4f}\n\n")

    print(f"📝 Academic report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive ablation study for academic reporting"
    )
    parser.add_argument(
        "--data_root", type=str, required=True, help="Path to Cityscapes dataset"
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of epochs per experiment"
    )
    parser.add_argument(
        "--categories",
        type=str,
        nargs="+",
        choices=[
            "architecture",
            "loss_functions",
            "data_augmentation",
            "optimization",
            "learning_rate",
            "batch_size",
            "resolution",
            "all",
        ],
        default=["all"],
        help="Which ablation categories to run",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="results/comprehensive_ablation",
        help="Directory to save results",
    )

    args = parser.parse_args()

    print("🔬 Comprehensive Ablation Study for Academic Reporting")
    print("=" * 60)
    print(f"Data root: {args.data_root}")
    print(f"Epochs per experiment: {args.epochs}")
    print(f"Categories: {args.categories}")
    print("Optimized for large GPU memory (140G)")

    # Get base configuration
    base_config = get_base_config_for_ablation(args.data_root, args.epochs)

    # Get experiments
    all_experiments = define_comprehensive_ablation_experiments()

    # Filter experiments
    if "all" not in args.categories:
        filtered_experiments = {
            k: v for k, v in all_experiments.items() if k in args.categories
        }
    else:
        filtered_experiments = all_experiments

    total_experiments = sum(len(exps) for exps in filtered_experiments.values())
    print(f"Total experiments to run: {total_experiments}")

    # Estimate time
    estimated_time = (
        total_experiments * args.epochs * 2
    )  # Rough estimate: 2 minutes per epoch
    print(f"Estimated total time: {estimated_time / 60:.1f} hours")

    # Run ablation study
    print("\n🚀 Starting comprehensive ablation study...")
    all_results, category_results = run_comprehensive_ablation(
        base_config=base_config,
        experiments_dict=filtered_experiments,
        data_root=args.data_root,
        epochs=args.epochs,
    )

    # Generate analysis
    analysis_dir = os.path.join(args.save_dir, "analysis")
    generate_comprehensive_analysis(all_results, category_results, analysis_dir)

    # Save raw results
    results_path = os.path.join(args.save_dir, "comprehensive_results.json")
    with open(results_path, "w") as f:
        # Prepare for JSON serialization
        serializable_results = {}
        for name, result in all_results.items():
            serializable_result = result.copy()
            if "history" in serializable_result:
                serializable_result.pop("history")  # Too large for JSON
            serializable_results[name] = serializable_result
        json.dump(serializable_results, f, indent=2)

    print("\n🎉 Comprehensive ablation study completed!")
    print(f"📊 Results saved in {args.save_dir}")
    print(f"📝 Academic report available at {analysis_dir}/ablation_study_report.md")


if __name__ == "__main__":
    main()
