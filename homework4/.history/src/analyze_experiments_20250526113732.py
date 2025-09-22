#!/usr/bin/env python3
"""
Script to analyze and compare multiple experiments
Generates comprehensive comparison plots and reports
"""

import argparse
import glob
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd


def load_experiment_data(experiments_dir="experiments"):
    """Load data from all experiments"""
    experiments = []

    for exp_dir in glob.glob(os.path.join(experiments_dir, "*")):
        if not os.path.isdir(exp_dir):
            continue

        exp_name = os.path.basename(exp_dir)

        # Load experiment summary
        summary_file = os.path.join(exp_dir, "experiment_summary.json")
        if os.path.exists(summary_file):
            with open(summary_file, "r") as f:
                summary = json.load(f)
                summary["experiment_name"] = exp_name
                experiments.append(summary)

    return experiments


def plot_experiment_comparison(experiments, save_dir="analysis_results"):
    """Create comparison plots across experiments"""
    os.makedirs(save_dir, exist_ok=True)

    if not experiments:
        print("No experiments found to compare")
        return

    # Extract data for comparison
    comparison_data = []
    for exp in experiments:
        if "summary_stats" in exp:
            stats = exp["summary_stats"]
            hyperparams = exp.get("hyperparameters", {})

            comparison_data.append(
                {
                    "experiment": exp["experiment_name"],
                    "mean_miou": stats["mean_miou"],
                    "std_miou": stats["std_miou"],
                    "best_miou": stats["best_miou"],
                    "learning_rate": hyperparams.get("learning_rate", "N/A"),
                    "batch_size": hyperparams.get("batch_size", "N/A"),
                    "ablation_study": hyperparams.get("ablation_study", "baseline"),
                    "total_time": exp.get("total_training_time", 0)
                    / 3600,  # Convert to hours
                }
            )

    if not comparison_data:
        print("No valid experiment data found")
        return

    df = pd.DataFrame(comparison_data)

    # Create comprehensive comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle("Experiment Comparison Analysis", fontsize=20, fontweight="bold")

    # Plot 1: Mean mIoU comparison
    ax1 = axes[0, 0]
    bars = ax1.bar(
        range(len(df)),
        df["mean_miou"],
        yerr=df["std_miou"],
        capsize=5,
        alpha=0.7,
        color="skyblue",
        edgecolor="navy",
    )
    ax1.set_title("Mean mIoU Comparison", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Experiment")
    ax1.set_ylabel("Mean mIoU")
    ax1.set_xticks(range(len(df)))
    ax1.set_xticklabels(df["experiment"], rotation=45, ha="right")
    ax1.grid(True, alpha=0.3)

    # Add value labels
    for i, (bar, mean_val, std_val) in enumerate(
        zip(bars, df["mean_miou"], df["std_miou"])
    ):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std_val + 0.001,
            f"{mean_val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Plot 2: Best mIoU vs Mean mIoU
    ax2 = axes[0, 1]
    scatter = ax2.scatter(
        df["mean_miou"],
        df["best_miou"],
        s=100,
        alpha=0.7,
        c=range(len(df)),
        cmap="viridis",
    )
    ax2.set_title("Best vs Mean mIoU", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Mean mIoU")
    ax2.set_ylabel("Best mIoU")
    ax2.grid(True, alpha=0.3)

    # Add diagonal line
    min_val = min(df["mean_miou"].min(), df["best_miou"].min())
    max_val = max(df["mean_miou"].max(), df["best_miou"].max())
    ax2.plot([min_val, max_val], [min_val, max_val], "r--", alpha=0.5, label="y=x")
    ax2.legend()

    # Plot 3: Training time comparison
    ax3 = axes[1, 0]
    ax3.bar(
        range(len(df)),
        df["total_time"],
        alpha=0.7,
        color="orange",
        edgecolor="darkorange",
    )
    ax3.set_title("Training Time Comparison", fontsize=14, fontweight="bold")
    ax3.set_xlabel("Experiment")
    ax3.set_ylabel("Training Time (hours)")
    ax3.set_xticks(range(len(df)))
    ax3.set_xticklabels(df["experiment"], rotation=45, ha="right")
    ax3.grid(True, alpha=0.3)

    # Plot 4: Ablation study grouping
    ax4 = axes[1, 1]
    ablation_groups = (
        df.groupby("ablation_study")["mean_miou"].agg(["mean", "std"]).reset_index()
    )
    bars = ax4.bar(
        range(len(ablation_groups)),
        ablation_groups["mean"],
        yerr=ablation_groups["std"],
        capsize=5,
        alpha=0.7,
        color="lightcoral",
        edgecolor="darkred",
    )
    ax4.set_title("Performance by Ablation Study", fontsize=14, fontweight="bold")
    ax4.set_xlabel("Ablation Study Type")
    ax4.set_ylabel("Mean mIoU")
    ax4.set_xticks(range(len(ablation_groups)))
    ax4.set_xticklabels(ablation_groups["ablation_study"], rotation=45, ha="right")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(save_dir, "experiment_comparison.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"📊 Experiment comparison saved to {plot_path}")

    return fig, df


def plot_hyperparameter_analysis(experiments, save_dir="analysis_results"):
    """Analyze the effect of different hyperparameters"""
    os.makedirs(save_dir, exist_ok=True)

    # Extract hyperparameter data
    hp_data = []
    for exp in experiments:
        if "summary_stats" in exp and "hyperparameters" in exp:
            stats = exp["summary_stats"]
            hp = exp["hyperparameters"]

            hp_data.append(
                {
                    "experiment": exp["experiment_name"],
                    "mean_miou": stats["mean_miou"],
                    "learning_rate": hp.get("learning_rate", 0.1),
                    "batch_size": hp.get("batch_size", 16),
                    "crop_size": hp.get("crop_size", 768),
                    "weight_decay": hp.get("weight_decay", 1e-4),
                }
            )

    if len(hp_data) < 2:
        print("Not enough experiments for hyperparameter analysis")
        return

    df = pd.DataFrame(hp_data)

    # Create hyperparameter analysis plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Hyperparameter Analysis", fontsize=16, fontweight="bold")

    # Learning rate vs performance
    if len(df["learning_rate"].unique()) > 1:
        axes[0, 0].scatter(df["learning_rate"], df["mean_miou"], s=100, alpha=0.7)
        axes[0, 0].set_title("Learning Rate vs Performance")
        axes[0, 0].set_xlabel("Learning Rate")
        axes[0, 0].set_ylabel("Mean mIoU")
        axes[0, 0].set_xscale("log")
        axes[0, 0].grid(True, alpha=0.3)

    # Batch size vs performance
    if len(df["batch_size"].unique()) > 1:
        axes[0, 1].scatter(
            df["batch_size"], df["mean_miou"], s=100, alpha=0.7, color="orange"
        )
        axes[0, 1].set_title("Batch Size vs Performance")
        axes[0, 1].set_xlabel("Batch Size")
        axes[0, 1].set_ylabel("Mean mIoU")
        axes[0, 1].grid(True, alpha=0.3)

    # Crop size vs performance
    if len(df["crop_size"].unique()) > 1:
        axes[1, 0].scatter(
            df["crop_size"], df["mean_miou"], s=100, alpha=0.7, color="green"
        )
        axes[1, 0].set_title("Crop Size vs Performance")
        axes[1, 0].set_xlabel("Crop Size")
        axes[1, 0].set_ylabel("Mean mIoU")
        axes[1, 0].grid(True, alpha=0.3)

    # Weight decay vs performance
    if len(df["weight_decay"].unique()) > 1:
        axes[1, 1].scatter(
            df["weight_decay"], df["mean_miou"], s=100, alpha=0.7, color="red"
        )
        axes[1, 1].set_title("Weight Decay vs Performance")
        axes[1, 1].set_xlabel("Weight Decay")
        axes[1, 1].set_ylabel("Mean mIoU")
        axes[1, 1].set_xscale("log")
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(save_dir, "hyperparameter_analysis.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"📈 Hyperparameter analysis saved to {plot_path}")

    return fig


def generate_analysis_report(experiments, comparison_df, save_dir="analysis_results"):
    """Generate a comprehensive analysis report"""
    os.makedirs(save_dir, exist_ok=True)

    report_path = os.path.join(save_dir, "analysis_report.md")

    with open(report_path, "w") as f:
        f.write("# Experiment Analysis Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Total Experiments:** {len(experiments)}\n\n")

        # Summary statistics
        f.write("## Summary Statistics\n\n")
        if not comparison_df.empty:
            f.write(
                f"**Best Overall Performance:** {comparison_df['mean_miou'].max():.4f} mIoU\n"
            )
            f.write(
                f"**Worst Overall Performance:** {comparison_df['mean_miou'].min():.4f} mIoU\n"
            )
            f.write(
                f"**Average Performance:** {comparison_df['mean_miou'].mean():.4f} ± {comparison_df['mean_miou'].std():.4f} mIoU\n\n"
            )

        # Top performing experiments
        f.write("## Top Performing Experiments\n\n")
        if not comparison_df.empty:
            top_experiments = comparison_df.nlargest(3, "mean_miou")
            f.write("| Rank | Experiment | Mean mIoU | Std mIoU | Best mIoU |\n")
            f.write("|------|------------|-----------|----------|----------|\n")
            for i, (_, row) in enumerate(top_experiments.iterrows(), 1):
                f.write(
                    f"| {i} | {row['experiment']} | {row['mean_miou']:.4f} | {row['std_miou']:.4f} | {row['best_miou']:.4f} |\n"
                )
            f.write("\n")

        # Ablation study results
        ablation_types = comparison_df["ablation_study"].unique()
        if len(ablation_types) > 1:
            f.write("## Ablation Study Results\n\n")
            for ablation in ablation_types:
                subset = comparison_df[comparison_df["ablation_study"] == ablation]
                if len(subset) > 0:
                    f.write(f"### {ablation.title()}\n")
                    f.write(
                        f"- **Mean Performance:** {subset['mean_miou'].mean():.4f} ± {subset['mean_miou'].std():.4f}\n"
                    )
                    f.write(
                        f"- **Best Performance:** {subset['mean_miou'].max():.4f}\n"
                    )
                    f.write(f"- **Number of Experiments:** {len(subset)}\n\n")

        # Visualizations
        f.write("## Visualizations\n\n")
        f.write("### Experiment Comparison\n")
        f.write("![Experiment Comparison](experiment_comparison.png)\n\n")
        f.write("### Hyperparameter Analysis\n")
        f.write("![Hyperparameter Analysis](hyperparameter_analysis.png)\n\n")

        # Recommendations
        f.write("## Recommendations\n\n")
        if not comparison_df.empty:
            best_exp = comparison_df.loc[comparison_df["mean_miou"].idxmax()]
            f.write(f"**Best Configuration:** {best_exp['experiment']}\n")
            f.write(f"- Learning Rate: {best_exp['learning_rate']}\n")
            f.write(f"- Batch Size: {best_exp['batch_size']}\n")
            f.write(
                f"- Performance: {best_exp['mean_miou']:.4f} ± {best_exp['std_miou']:.4f} mIoU\n\n"
            )

    print(f"📄 Analysis report generated: {report_path}")
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Analyze and compare experiments")
    parser.add_argument(
        "--experiments_dir",
        type=str,
        default="experiments",
        help="Directory containing experiment results",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="analysis_results",
        help="Directory to save analysis results",
    )

    args = parser.parse_args()

    print("🔍 Loading experiment data...")
    experiments = load_experiment_data(args.experiments_dir)

    if not experiments:
        print("❌ No experiments found!")
        return

    print(f"📊 Found {len(experiments)} experiments")

    # Generate comparison plots
    print("📈 Generating comparison plots...")
    fig, comparison_df = plot_experiment_comparison(experiments, args.output_dir)

    # Generate hyperparameter analysis
    print("🔬 Analyzing hyperparameters...")
    plot_hyperparameter_analysis(experiments, args.output_dir)

    # Generate comprehensive report
    print("📄 Generating analysis report...")
    generate_analysis_report(experiments, comparison_df, args.output_dir)

    print(f"✅ Analysis complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
