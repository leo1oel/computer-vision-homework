#!/usr/bin/env python3
"""
Experiment logging and visualization module
Records hyperparameters, training curves, and generates plots
"""

import json
import os
import time
from collections import defaultdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class ExperimentLogger:
    """Comprehensive experiment logging and visualization"""

    def __init__(self, experiment_name, log_dir="experiments"):
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        self.experiment_dir = os.path.join(log_dir, experiment_name)

        # Create directories
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "plots"), exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "checkpoints"), exist_ok=True)

        # Initialize logging data
        self.hyperparameters = {}
        self.metrics_history = defaultdict(list)
        self.metrics_entries = []  # Store complete metric entries for CSV export
        self.fold_results = []
        self.start_time = time.time()

        # Set up plotting style
        plt.style.use("seaborn-v0_8")
        sns.set_palette("husl")

        print(f"📊 Experiment logger initialized: {experiment_name}")
        print(f"📁 Log directory: {self.experiment_dir}")

    def log_hyperparameters(self, params_dict):
        """Log hyperparameters"""
        self.hyperparameters.update(params_dict)

        # Save hyperparameters to file
        with open(os.path.join(self.experiment_dir, "hyperparameters.json"), "w") as f:
            json.dump(self.hyperparameters, f, indent=2, default=str)

        print("✅ Hyperparameters logged")

    def log_metrics(self, iteration, metrics_dict, fold=None):
        """Log training metrics"""
        timestamp = time.time() - self.start_time

        log_entry = {
            "iteration": iteration,
            "timestamp": timestamp,
            "fold": fold,
            **metrics_dict,
        }

        # Add to history
        for key, value in log_entry.items():
            self.metrics_history[key].append(value)

        # Save individual metric entries to a list for CSV export
        # This avoids the issue of different array lengths
        if not hasattr(self, "metrics_entries"):
            self.metrics_entries = []

        self.metrics_entries.append(log_entry)

        # Save to CSV using the entries list instead of trying to create DataFrame from defaultdict
        try:
            df = pd.DataFrame(self.metrics_entries)
            df.to_csv(
                os.path.join(self.experiment_dir, "metrics_history.csv"), index=False
            )
        except Exception:
            # If CSV saving fails, just continue - we can still plot from metrics_history
            pass

    def log_fold_result(self, fold_idx, fold_result):
        """Log results from a single fold"""
        fold_data = {
            "fold": fold_idx,
            "timestamp": datetime.now().isoformat(),
            **fold_result,
        }
        self.fold_results.append(fold_data)

        # Save fold results
        with open(os.path.join(self.experiment_dir, "fold_results.json"), "w") as f:
            json.dump(self.fold_results, f, indent=2, default=str)

    def plot_training_curves(self, save=True):
        """Generate training curve plots"""
        if not self.metrics_history:
            print("⚠️ No metrics to plot")
            return

        # Use metrics_entries if available, otherwise try to create DataFrame from metrics_history
        try:
            if hasattr(self, "metrics_entries") and self.metrics_entries:
                df = pd.DataFrame(self.metrics_entries)
            else:
                # Fallback: create DataFrame from metrics_history, handling different lengths
                # Find the minimum length across all metrics
                min_length = min(
                    len(values) for values in self.metrics_history.values()
                )
                truncated_metrics = {
                    key: values[:min_length]
                    for key, values in self.metrics_history.items()
                }
                df = pd.DataFrame(truncated_metrics)
        except Exception as e:
            print(f"⚠️ Error creating DataFrame for plotting: {e}")
            return

        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(
            f"Training Curves - {self.experiment_name}", fontsize=16, fontweight="bold"
        )

        # Plot 1: Loss curve
        if "loss" in df.columns:
            axes[0, 0].plot(df["iteration"], df["loss"], "b-", alpha=0.7, linewidth=2)
            axes[0, 0].set_title("Training Loss", fontweight="bold")
            axes[0, 0].set_xlabel("Iteration")
            axes[0, 0].set_ylabel("Loss")
            axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Validation mIoU
        if "val_miou" in df.columns:
            axes[0, 1].plot(
                df["iteration"], df["val_miou"], "g-", alpha=0.7, linewidth=2
            )
            axes[0, 1].set_title("Validation mIoU", fontweight="bold")
            axes[0, 1].set_xlabel("Iteration")
            axes[0, 1].set_ylabel("mIoU")
            axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Validation Accuracy
        if "val_acc" in df.columns:
            axes[1, 0].plot(
                df["iteration"], df["val_acc"], "r-", alpha=0.7, linewidth=2
            )
            axes[1, 0].set_title("Validation Accuracy", fontweight="bold")
            axes[1, 0].set_xlabel("Iteration")
            axes[1, 0].set_ylabel("Accuracy")
            axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Learning Rate (if available)
        if "learning_rate" in df.columns:
            axes[1, 1].plot(
                df["iteration"], df["learning_rate"], "m-", alpha=0.7, linewidth=2
            )
            axes[1, 1].set_title("Learning Rate", fontweight="bold")
            axes[1, 1].set_xlabel("Iteration")
            axes[1, 1].set_ylabel("Learning Rate")
            axes[1, 1].set_yscale("log")
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # If no LR data, plot loss vs validation metrics
            if "loss" in df.columns and "val_miou" in df.columns:
                ax2 = axes[1, 1]
                ax2_twin = ax2.twinx()

                line1 = ax2.plot(
                    df["iteration"],
                    df["loss"],
                    "b-",
                    alpha=0.7,
                    linewidth=2,
                    label="Loss",
                )
                line2 = ax2_twin.plot(
                    df["iteration"],
                    df["val_miou"],
                    "g-",
                    alpha=0.7,
                    linewidth=2,
                    label="Val mIoU",
                )

                ax2.set_xlabel("Iteration")
                ax2.set_ylabel("Loss", color="b")
                ax2_twin.set_ylabel("mIoU", color="g")
                ax2.set_title("Loss vs Validation mIoU", fontweight="bold")

                # Combine legends
                lines = line1 + line2
                labels = [l.get_label() for l in lines]
                ax2.legend(lines, labels, loc="center right")

        plt.tight_layout()

        if save:
            plot_path = os.path.join(
                self.experiment_dir, "plots", "training_curves.png"
            )
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            print(f"📈 Training curves saved to {plot_path}")

        return fig

    def plot_cross_validation_results(self, save=True):
        """Plot cross-validation results"""
        if not self.fold_results:
            print("⚠️ No fold results to plot")
            return

        # Extract metrics from fold results
        fold_data = []
        for result in self.fold_results:
            if "final_scores" in result:
                scores = result["final_scores"]
                fold_data.append(
                    {
                        "fold": result["fold"],
                        "miou": scores.get("Mean IoU", 0),
                        "accuracy": scores.get("Overall Acc", 0),
                        "training_time": result.get("training_time", 0),
                    }
                )

        if not fold_data:
            print("⚠️ No valid fold data to plot")
            return

        df = pd.DataFrame(fold_data)

        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(
            f"Cross-Validation Results - {self.experiment_name}",
            fontsize=16,
            fontweight="bold",
        )

        # Plot 1: mIoU across folds
        axes[0].bar(
            df["fold"], df["miou"], alpha=0.7, color="skyblue", edgecolor="navy"
        )
        axes[0].axhline(
            df["miou"].mean(),
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {df['miou'].mean():.4f}",
        )
        axes[0].set_title("mIoU per Fold", fontweight="bold")
        axes[0].set_xlabel("Fold")
        axes[0].set_ylabel("mIoU")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Accuracy across folds
        axes[1].bar(
            df["fold"],
            df["accuracy"],
            alpha=0.7,
            color="lightgreen",
            edgecolor="darkgreen",
        )
        axes[1].axhline(
            df["accuracy"].mean(),
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {df['accuracy'].mean():.4f}",
        )
        axes[1].set_title("Accuracy per Fold", fontweight="bold")
        axes[1].set_xlabel("Fold")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Plot 3: Training time per fold
        axes[2].bar(
            df["fold"],
            df["training_time"] / 3600,
            alpha=0.7,
            color="orange",
            edgecolor="darkorange",
        )  # Convert to hours
        axes[2].set_title("Training Time per Fold", fontweight="bold")
        axes[2].set_xlabel("Fold")
        axes[2].set_ylabel("Time (hours)")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            plot_path = os.path.join(
                self.experiment_dir, "plots", "cross_validation_results.png"
            )
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            print(f"📊 Cross-validation results saved to {plot_path}")

        return fig

    def plot_ablation_comparison(self, comparison_experiments, save=True):
        """Compare results across different ablation studies"""
        results = []

        # Load results from different experiments
        for exp_name in comparison_experiments:
            exp_dir = os.path.join(self.log_dir, exp_name)
            results_file = os.path.join(exp_dir, "fold_results.json")

            if os.path.exists(results_file):
                with open(results_file, "r") as f:
                    fold_results = json.load(f)

                # Calculate mean performance
                miou_scores = [
                    r["final_scores"]["Mean IoU"]
                    for r in fold_results
                    if "final_scores" in r
                ]
                if miou_scores:
                    results.append(
                        {
                            "experiment": exp_name,
                            "mean_miou": np.mean(miou_scores),
                            "std_miou": np.std(miou_scores),
                        }
                    )

        if not results:
            print("⚠️ No comparison data available")
            return

        df = pd.DataFrame(results)

        # Create comparison plot
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))

        bars = ax.bar(
            range(len(df)),
            df["mean_miou"],
            yerr=df["std_miou"],
            capsize=5,
            alpha=0.7,
            color="lightcoral",
            edgecolor="darkred",
        )

        ax.set_title("Ablation Study Comparison", fontsize=16, fontweight="bold")
        ax.set_xlabel("Experiment")
        ax.set_ylabel("Mean mIoU")
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df["experiment"], rotation=45, ha="right")
        ax.grid(True, alpha=0.3)

        # Add value labels on bars
        for i, (bar, mean_val, std_val) in enumerate(
            zip(bars, df["mean_miou"], df["std_miou"])
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std_val + 0.001,
                f"{mean_val:.4f}±{std_val:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()

        if save:
            plot_path = os.path.join(
                self.experiment_dir, "plots", "ablation_comparison.png"
            )
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            print(f"📊 Ablation comparison saved to {plot_path}")

        return fig

    def generate_experiment_report(self):
        """Generate a comprehensive experiment report"""
        report_path = os.path.join(self.experiment_dir, "experiment_report.md")

        with open(report_path, "w") as f:
            f.write(f"# Experiment Report: {self.experiment_name}\n\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # Hyperparameters
            f.write("## Hyperparameters\n\n")
            f.write("| Parameter | Value |\n")
            f.write("|-----------|-------|\n")
            for key, value in self.hyperparameters.items():
                f.write(f"| {key} | {value} |\n")
            f.write("\n")

            # Cross-validation results
            if self.fold_results:
                f.write("## Cross-Validation Results\n\n")
                miou_scores = [
                    r["final_scores"]["Mean IoU"]
                    for r in self.fold_results
                    if "final_scores" in r
                ]
                acc_scores = [
                    r["final_scores"]["Overall Acc"]
                    for r in self.fold_results
                    if "final_scores" in r
                ]

                if miou_scores:
                    f.write(
                        f"**Mean mIoU:** {np.mean(miou_scores):.4f} ± {np.std(miou_scores):.4f}\n\n"
                    )
                    f.write(
                        f"**Mean Accuracy:** {np.mean(acc_scores):.4f} ± {np.std(acc_scores):.4f}\n\n"
                    )

                f.write("### Per-Fold Results\n\n")
                f.write("| Fold | mIoU | Accuracy | Training Time (min) |\n")
                f.write("|------|------|----------|--------------------|\n")
                for result in self.fold_results:
                    if "final_scores" in result:
                        scores = result["final_scores"]
                        time_min = result.get("training_time", 0) / 60
                        f.write(
                            f"| {result['fold']} | {scores['Mean IoU']:.4f} | {scores['Overall Acc']:.4f} | {time_min:.1f} |\n"
                        )
                f.write("\n")

            # Training curves
            f.write("## Visualizations\n\n")
            f.write("### Training Curves\n")
            f.write("![Training Curves](plots/training_curves.png)\n\n")

            if self.fold_results:
                f.write("### Cross-Validation Results\n")
                f.write(
                    "![Cross-Validation Results](plots/cross_validation_results.png)\n\n"
                )

        print(f"📄 Experiment report generated: {report_path}")
        return report_path

    def save_final_results(self):
        """Save final experiment summary"""
        summary = {
            "experiment_name": self.experiment_name,
            "timestamp": datetime.now().isoformat(),
            "hyperparameters": self.hyperparameters,
            "fold_results": self.fold_results,
            "total_training_time": time.time() - self.start_time,
        }

        # Calculate summary statistics
        if self.fold_results:
            miou_scores = [
                r["final_scores"]["Mean IoU"]
                for r in self.fold_results
                if "final_scores" in r
            ]
            if miou_scores:
                summary["summary_stats"] = {
                    "mean_miou": float(np.mean(miou_scores)),
                    "std_miou": float(np.std(miou_scores)),
                    "best_miou": float(np.max(miou_scores)),
                    "worst_miou": float(np.min(miou_scores)),
                }

        # Save summary
        with open(
            os.path.join(self.experiment_dir, "experiment_summary.json"), "w"
        ) as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"💾 Final results saved to {self.experiment_dir}")
        return summary


def create_experiment_logger(opts, experiment_type="baseline"):
    """Create an experiment logger based on options"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if opts.ablation_study:
        exp_name = f"{experiment_type}_{opts.ablation_study}_{timestamp}"
    else:
        exp_name = f"{experiment_type}_{timestamp}"

    logger = ExperimentLogger(exp_name)

    # Log hyperparameters
    hyperparams = {
        "dataset": opts.dataset,
        "model": opts.model,
        "learning_rate": opts.lr,
        "batch_size": opts.batch_size,
        "crop_size": opts.crop_size,
        "output_stride": opts.output_stride,
        "cv_folds": opts.cv_folds,
        "total_iterations": opts.total_itrs,
        "loss_type": opts.loss_type,
        "weight_decay": opts.weight_decay,
        "lr_policy": opts.lr_policy,
        "ablation_study": opts.ablation_study,
        "ablation_params": opts.ablation_params,
    }

    logger.log_hyperparameters(hyperparams)
    return logger
