#!/usr/bin/env python3
"""
Script to run different ablation studies and experiments
"""

import json
import subprocess
import sys


def run_command(cmd):
    """Run a command and return the result"""
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        return False
    return True


def run_baseline_experiment(data_root, gpu_id=0, cv_folds=5):
    """Run baseline experiment with cross validation"""
    cmd = f"""python3 main_improved.py \
        --dataset cityscapes \
        --data_root {data_root} \
        --gpu_id {gpu_id} \
        --lr 0.1 \
        --crop_size 768 \
        --batch_size 16 \
        --output_stride 16 \
        --cv_folds {cv_folds} \
        --total_itrs 15000 \
        --val_interval 500"""

    return run_command(cmd)


def run_data_augmentation_ablation(data_root, gpu_id=0, cv_folds=3):
    """Run data augmentation ablation study"""
    experiments = [
        {
            "name": "no_augmentation",
            "params": {"color_jitter": False, "horizontal_flip": False},
        },
        {
            "name": "only_color_jitter",
            "params": {"color_jitter": True, "horizontal_flip": False},
        },
        {
            "name": "only_horizontal_flip",
            "params": {"color_jitter": False, "horizontal_flip": True},
        },
        {
            "name": "full_augmentation",
            "params": {"color_jitter": True, "horizontal_flip": True},
        },
    ]

    for exp in experiments:
        params_json = json.dumps(exp["params"])
        cmd = f"""python3 main_improved.py \
            --dataset cityscapes \
            --data_root {data_root} \
            --gpu_id {gpu_id} \
            --lr 0.1 \
            --crop_size 768 \
            --batch_size 16 \
            --output_stride 16 \
            --cv_folds {cv_folds} \
            --total_itrs 10000 \
            --val_interval 500 \
            --ablation_study data_augmentation \
            --ablation_params '{params_json}'"""

        print(f"\n=== Running Data Augmentation Ablation: {exp['name']} ===")
        if not run_command(cmd):
            print(f"Failed to run experiment: {exp['name']}")
            return False

    return True


def run_learning_rate_ablation(data_root, gpu_id=0, cv_folds=3):
    """Run learning rate ablation study"""
    learning_rates = [0.01, 0.05, 0.1, 0.2]

    for lr in learning_rates:
        params_json = json.dumps({"lr": lr})
        cmd = f"""python3 main_improved.py \
            --dataset cityscapes \
            --data_root {data_root} \
            --gpu_id {gpu_id} \
            --lr {lr} \
            --crop_size 768 \
            --batch_size 16 \
            --output_stride 16 \
            --cv_folds {cv_folds} \
            --total_itrs 10000 \
            --val_interval 500 \
            --ablation_study learning_rate \
            --ablation_params '{params_json}'"""

        print(f"\n=== Running Learning Rate Ablation: lr={lr} ===")
        if not run_command(cmd):
            print(f"Failed to run experiment with lr={lr}")
            return False

    return True


def run_loss_function_ablation(data_root, gpu_id=0, cv_folds=3):
    """Run loss function ablation study"""
    loss_functions = ["cross_entropy", "focal_loss"]

    for loss_type in loss_functions:
        params_json = json.dumps({"loss_type": loss_type})
        cmd = f"""python3 main_improved.py \
            --dataset cityscapes \
            --data_root {data_root} \
            --gpu_id {gpu_id} \
            --lr 0.1 \
            --crop_size 768 \
            --batch_size 16 \
            --output_stride 16 \
            --cv_folds {cv_folds} \
            --total_itrs 10000 \
            --val_interval 500 \
            --ablation_study loss_function \
            --ablation_params '{params_json}'"""

        print(f"\n=== Running Loss Function Ablation: {loss_type} ===")
        if not run_command(cmd):
            print(f"Failed to run experiment with loss_type={loss_type}")
            return False

    return True


def run_batch_size_ablation(data_root, gpu_id=0, cv_folds=3):
    """Run batch size ablation study"""
    batch_sizes = [8, 16, 32]

    for batch_size in batch_sizes:
        params_json = json.dumps({"batch_size": batch_size})
        cmd = f"""python3 main_improved.py \
            --dataset cityscapes \
            --data_root {data_root} \
            --gpu_id {gpu_id} \
            --lr 0.1 \
            --crop_size 768 \
            --batch_size {batch_size} \
            --output_stride 16 \
            --cv_folds {cv_folds} \
            --total_itrs 10000 \
            --val_interval 500 \
            --ablation_study batch_size \
            --ablation_params '{params_json}'"""

        print(f"\n=== Running Batch Size Ablation: batch_size={batch_size} ===")
        if not run_command(cmd):
            print(f"Failed to run experiment with batch_size={batch_size}")
            return False

    return True


def analyze_results():
    """Analyze and compare results from different experiments"""
    import glob

    result_files = glob.glob("cv_results_*.json")
    if not result_files:
        print("No result files found!")
        return

    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 60)

    results = []
    for file in result_files:
        with open(file, "r") as f:
            data = json.load(f)
            results.append(
                {
                    "experiment": file.replace("cv_results_", "").replace(".json", ""),
                    "mean_miou": data["mean_miou"],
                    "std_miou": data["std_miou"],
                    "ablation_study": data.get("ablation_study", "baseline"),
                    "ablation_params": data.get("ablation_params", "N/A"),
                }
            )

    # Sort by mean mIoU
    results.sort(key=lambda x: x["mean_miou"], reverse=True)

    print(
        f"{'Rank':<4} {'Experiment':<20} {'Mean mIoU':<12} {'Std mIoU':<10} {'Parameters':<30}"
    )
    print("-" * 80)

    for i, result in enumerate(results, 1):
        params_str = (
            str(result["ablation_params"])[:30]
            if result["ablation_params"] != "N/A"
            else "N/A"
        )
        print(
            f"{i:<4} {result['experiment']:<20} {result['mean_miou']:<12.4f} {result['std_miou']:<10.4f} {params_str:<30}"
        )

    print("\nBest performing experiment:")
    best = results[0]
    print(f"  - Experiment: {best['experiment']}")
    print(f"  - Mean mIoU: {best['mean_miou']:.4f} ± {best['std_miou']:.4f}")
    print(f"  - Parameters: {best['ablation_params']}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_experiments.py <command> [data_root] [gpu_id]")
        print("\nCommands:")
        print("  baseline              - Run baseline experiment with 5-fold CV")
        print("  data_augmentation     - Run data augmentation ablation study")
        print("  learning_rate         - Run learning rate ablation study")
        print("  loss_function         - Run loss function ablation study")
        print("  batch_size            - Run batch size ablation study")
        print("  all_ablations         - Run all ablation studies")
        print("  analyze               - Analyze and compare results")
        print("\nExample:")
        print("  python run_experiments.py baseline ./datasets/data/cityscapes 0")
        return

    command = sys.argv[1]
    data_root = sys.argv[2] if len(sys.argv) > 2 else "./datasets/data/cityscapes"
    gpu_id = sys.argv[3] if len(sys.argv) > 3 else "0"

    print(f"Data root: {data_root}")
    print(f"GPU ID: {gpu_id}")

    if command == "baseline":
        print("Running baseline experiment...")
        run_baseline_experiment(data_root, gpu_id, cv_folds=5)

    elif command == "data_augmentation":
        print("Running data augmentation ablation study...")
        run_data_augmentation_ablation(data_root, gpu_id)

    elif command == "learning_rate":
        print("Running learning rate ablation study...")
        run_learning_rate_ablation(data_root, gpu_id)

    elif command == "loss_function":
        print("Running loss function ablation study...")
        run_loss_function_ablation(data_root, gpu_id)

    elif command == "batch_size":
        print("Running batch size ablation study...")
        run_batch_size_ablation(data_root, gpu_id)

    elif command == "all_ablations":
        print("Running all ablation studies...")
        print("This will take a long time!")
        run_data_augmentation_ablation(data_root, gpu_id)
        run_learning_rate_ablation(data_root, gpu_id)
        run_loss_function_ablation(data_root, gpu_id)
        run_batch_size_ablation(data_root, gpu_id)

    elif command == "analyze":
        analyze_results()

    else:
        print(f"Unknown command: {command}")
        return

    print("\nExperiment completed!")


if __name__ == "__main__":
    main()
