# src/main.py
import argparse
import datetime
import json
import os

import numpy as np
import torch
import torch.multiprocessing as mp
from sklearn.model_selection import KFold  # 确保导入 KFold
from torchvision import transforms as T  # 确保导入 T

from dataset import CityscapesDataset  # 直接从 dataset 导入 CityscapesDataset

# from train import CityscapesDataset as TrainCityscapesDataset # 不再需要这样导入
from evaluate import DEFAULT_EVAL_CONFIG, evaluate_model

# from dataset import CityscapesDataset # 已在上面导入
from model import UNet

# 导入项目文件
from train import CONFIG as TRAIN_DEFAULT_CONFIG
from train import main_train_fold
from utils import set_seed
from visualize import (
    plot_training_history,
    visualize_segmentation,
)  # mask_to_rgb, denormalize_image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train semantic segmentation model on Cityscapes"
    )

    # Data parameters
    parser.add_argument(
        "--data_root", type=str, required=True, help="Path to Cityscapes dataset"
    )
    parser.add_argument("--img_height", type=int, default=256, help="Image height")
    parser.add_argument("--img_width", type=int, default=512, help="Image width")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of workers for data loading"
    )

    # Model parameters
    parser.add_argument(
        "--base_channels", type=int, default=64, help="Number of base channels in UNet"
    )
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate")
    parser.add_argument(
        "--bilinear", action="store_true", help="Use bilinear upsampling"
    )

    # Training parameters
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument(
        "--learning_rate", type=float, default=1e-4, help="Learning rate"
    )
    parser.add_argument(
        "--min_lr", type=float, default=1e-6, help="Minimum learning rate"
    )
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adam", "adamw"],
        help="Optimizer",
    )
    parser.add_argument(
        "--loss_alpha", type=float, default=0.5, help="Alpha for combined loss"
    )
    parser.add_argument(
        "--grad_clip", type=float, default=1.0, help="Gradient clipping value"
    )

    # Learning rate scheduler
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        choices=["cosine", "reduce_on_plateau", "none"],
        help="Learning rate scheduler",
    )
    parser.add_argument(
        "--lr_scheduler_patience",
        type=int,
        default=5,
        help="Patience for ReduceLROnPlateau",
    )
    parser.add_argument(
        "--lr_scheduler_factor",
        type=float,
        default=0.1,
        help="Factor for ReduceLROnPlateau",
    )

    # Cross-validation
    parser.add_argument(
        "--k_folds", type=int, default=5, help="Number of folds for cross-validation"
    )

    # Logging and visualization
    parser.add_argument(
        "--log_interval", type=int, default=100, help="Logging interval"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="results/checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--log_dir", type=str, default="results/logs", help="Log directory"
    )
    parser.add_argument(
        "--visualization_dir",
        type=str,
        default="results/visualizations",
        help="Visualization directory",
    )

    # Other
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume from")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )

    return parser.parse_args()


def handle_train_command(args):
    """Handles the 'train' command."""
    print("Initiating training process...")

    train_config = TRAIN_DEFAULT_CONFIG.copy()
    train_config["num_classes"] = (
        CityscapesDataset.NUM_CLASSES
    )  # 从 dataset.py 获取最新的 NUM_CLASSES
    train_config["ignore_index"] = CityscapesDataset.CITYSCAPES_IGNORE_LABEL

    cli_args = vars(args)
    for key, value in cli_args.items():
        if key in train_config and value is not None:
            train_config[key] = value

    if args.lr is not None:
        train_config["learning_rate"] = args.lr
    if args.data_root is not None:
        train_config["data_root"] = args.data_root
    if args.checkpoint_dir is not None:
        train_config["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir is not None:
        train_config["log_dir"] = args.log_dir
    if args.resume_checkpoint is not None:
        train_config["resume_checkpoint"] = args.resume_checkpoint
    if args.num_classes is not None:
        train_config["num_classes"] = args.num_classes  # 允许命令行覆盖

    print("Effective Training Configuration (from main.py):")
    for key, value in train_config.items():
        print(f"  {key}: {value}")
    print("-" * 30)

    torch.manual_seed(train_config["seed"])
    np.random.seed(train_config["seed"])
    if train_config["device"] == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed(train_config["seed"])

    os.makedirs(train_config["checkpoint_dir"], exist_ok=True)
    os.makedirs(train_config["log_dir"], exist_ok=True)

    log_file_path = os.path.join(
        train_config["log_dir"], f"training_log_{train_config['run_id']}.txt"
    )
    with open(log_file_path, "w") as f:
        f.write("Training Configuration (from main.py):\n")
        for key, value in train_config.items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")
    print(f"Logging to {log_file_path}")

    if train_config["k_folds"] > 1:
        print(f"Starting {train_config['k_folds']}-fold Cross-Validation...")

        # 为 K-Fold 创建基础数据集实例，并应用变换
        # 这些变换应该与 train.py 中期望的一致
        kfold_image_transforms = T.Compose(
            [
                T.Resize(
                    (train_config["img_height"], train_config["img_width"]),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        kfold_target_transforms = T.Compose(
            [
                T.Resize(
                    (train_config["img_height"], train_config["img_width"]),
                    interpolation=T.InterpolationMode.NEAREST,
                ),
            ]
        )

        # 假设我们使用 'train' split 作为 K-Fold 的基础数据源
        # 您也可以考虑合并 'train' 和 'val' split 来创建 K-Fold 的源数据
        try:
            full_dataset_for_kfold = CityscapesDataset(
                data_root=train_config["data_root"],
                split="train",  # 使用 'train' split 作为 K-Fold 的源
                image_transforms=kfold_image_transforms,
                target_transforms=kfold_target_transforms,
            )
            if len(full_dataset_for_kfold) == 0:
                raise ValueError(
                    "K-Fold source dataset is empty. Check data_root and 'train' split."
                )
            all_sample_indices = list(range(len(full_dataset_for_kfold)))
        except Exception as e:
            print(f"Error creating dataset for K-Fold: {e}. Aborting K-Fold.")
            # 可选：回退到单次运行
            # train_config["k_folds"] = 1
            # (或者直接在此处调用单次运行逻辑然后返回)
            return  # 提前退出训练命令处理

        kf = KFold(
            n_splits=train_config["k_folds"],
            shuffle=True,
            random_state=train_config["seed"],
        )
        fold_mious = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(all_sample_indices)):
            print(
                f"\n--- Main.py: Starting Fold {fold + 1}/{train_config['k_folds']} ---"
            )
            # 调用 train.py 中的 main_train_fold，传递完整数据集实例和索引
            fold_best_miou = main_train_fold(
                fold,
                train_idx,
                val_idx,
                full_dataset_for_kfold,  # 传递已创建的完整数据集实例
                train_config.copy(),
            )  # 传递配置的副本以防意外修改
            fold_mious.append(fold_best_miou)
            with open(log_file_path, "a") as f:
                f.write(
                    f"Fold {fold + 1}/{train_config['k_folds']} - Best MIoU: {fold_best_miou:.4f}\n"
                )

        if fold_mious:  # 确保列表不为空
            avg_miou = np.mean(fold_mious)
            std_miou = np.std(fold_mious)
            print("\n--- Cross-Validation Summary (from main.py) ---")
            print(f"MIoUs per fold: {[f'{m:.4f}' for m in fold_mious]}")
            print(f"Average MIoU: {avg_miou:.4f} +/- {std_miou:.4f}")
            with open(log_file_path, "a") as f:
                f.write(
                    f"\nCross-Validation Average MIoU: {avg_miou:.4f} +/- {std_miou:.4f}\n"
                )
        else:
            print("K-Fold training did not produce any results.")

    else:  # 单次训练/验证 (k_folds <= 1)
        print("Starting single train/validation run (from main.py)...")
        # 对于单次运行，main_train_fold 内部会自己创建 'train' 和 'val' 数据集
        # 第四个参数 full_dataset_instance_for_kfold 为 None
        final_miou = main_train_fold(0, None, None, None, train_config)
        print("\n--- Single Run Summary (from main.py) ---")
        print(f"Best MIoU: {final_miou:.4f}")
        with open(log_file_path, "a") as f:
            f.write(f"\nSingle Run Best MIoU: {final_miou:.4f}\n")

    print(
        f"Training finished. Logs and checkpoints saved in '{train_config['log_dir']}' and '{train_config['checkpoint_dir']}'."
    )


def handle_evaluate_command(args):
    """Handles the 'evaluate' command."""
    print("Initiating evaluation process...")
    eval_config = DEFAULT_EVAL_CONFIG.copy()
    eval_config["num_classes"] = CityscapesDataset.NUM_CLASSES  # 从 dataset.py 获取
    eval_config["ignore_index"] = CityscapesDataset.CITYSCAPES_IGNORE_LABEL

    cli_args = vars(args)
    for key, value in cli_args.items():
        if key in eval_config and value is not None:
            eval_config[key] = value

    if args.data_root is not None:
        eval_config["data_root"] = args.data_root
    if args.checkpoint_path is not None:
        eval_config["checkpoint_path"] = args.checkpoint_path
    else:
        print("Error: --checkpoint_path is required for evaluation.")
        return
    if args.num_classes is not None:
        eval_config["num_classes"] = args.num_classes  # 允许命令行覆盖

    print("Effective Evaluation Configuration:")
    for key, value in eval_config.items():
        print(f"  {key}: {value}")
    print("-" * 30)

    evaluate_model(eval_config)


def handle_visualize_results_command(args):
    """Handles 'visualize results' command."""
    print(f"Visualizing {args.num_samples} segmentation results...")

    # 基础配置
    vis_config = {
        "data_root": args.data_root,
        "checkpoint_path": args.checkpoint_path,
        "eval_split": args.split,  # 'split' 来自命令行参数
        "num_samples": args.num_samples,
        "save_dir": args.save_dir,
        "device": args.device,
        "img_height": args.img_height or 256,
        "img_width": args.img_width or 512,
        "num_classes": args.num_classes
        or CityscapesDataset.NUM_CLASSES,  # 优先命令行，其次 dataset.py
        "ignore_index": CityscapesDataset.CITYSCAPES_IGNORE_LABEL,
    }

    if not os.path.exists(vis_config["checkpoint_path"]):
        print(f"Error: Checkpoint file not found at {vis_config['checkpoint_path']}")
        return

    device = torch.device(vis_config["device"])

    checkpoint = torch.load(vis_config["checkpoint_path"], map_location="cpu")
    train_config_from_ckpt = checkpoint.get("config", {})

    # 优先使用检查点中的类别数，其次是命令行，最后是 dataset.py 的默认值
    model_n_classes = train_config_from_ckpt.get(
        "num_classes", vis_config["num_classes"]
    )
    img_h = train_config_from_ckpt.get("img_height", vis_config["img_height"])
    img_w = train_config_from_ckpt.get("img_width", vis_config["img_width"])
    ignore_idx = train_config_from_ckpt.get("ignore_index", vis_config["ignore_index"])

    model = UNet(n_channels=3, n_classes=model_n_classes).to(device)
    if "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    print(f"Model loaded from {vis_config['checkpoint_path']}")

    image_transforms = T.Compose(
        [
            T.Resize((img_h, img_w), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    target_transforms = T.Compose(
        [
            T.Resize((img_h, img_w), interpolation=T.InterpolationMode.NEAREST),
        ]
    )

    vis_dataset = CityscapesDataset(
        data_root=vis_config["data_root"],
        split=vis_config["eval_split"],
        image_transforms=image_transforms,
        target_transforms=target_transforms,
    )
    if len(vis_dataset) == 0:
        print(
            f"Error: Dataset for visualization is empty (split: {vis_config['eval_split']}). Check data_root."
        )
        return

    vis_loader = torch.utils.data.DataLoader(vis_dataset, batch_size=1, shuffle=True)
    os.makedirs(vis_config["save_dir"], exist_ok=True)

    with torch.no_grad():
        for i, data_batch in enumerate(vis_loader):
            if i >= vis_config["num_samples"]:
                break

            image_tensor, true_mask_tensor = data_batch  # 假设总是返回图像和掩码
            image_tensor = image_tensor.to(device)

            pred_logits = model(image_tensor)
            pred_mask_tensor = torch.argmax(pred_logits, dim=1).squeeze(0).cpu()

            original_img_filename = f"sample_{i}"  # 简化的文件名
            # 尝试获取更具体的文件名 (需要数据集支持或修改返回格式)
            # current_sample_idx = i # 假设 DataLoader 未打乱或我们有其他方式获取原始索引
            # if hasattr(vis_dataset, 'image_files') and current_sample_idx < len(vis_dataset.image_files):
            #     original_img_filename = os.path.splitext(os.path.basename(vis_dataset.image_files[current_sample_idx]))[0]

            save_path = os.path.join(
                vis_config["save_dir"], f"visualization_{original_img_filename}.png"
            )

            visualize_segmentation(
                image_tensor.squeeze(0).cpu(),
                true_mask_tensor.squeeze(0).cpu(),
                pred_mask_tensor,
                num_classes=model_n_classes,  # 使用从模型或检查点确定的类别数
                ignore_index=ignore_idx,
                save_path=save_path,
                title_suffix=f"Sample {i + 1}",
            )
    print(
        f"Saved {min(i, vis_config['num_samples'])} visualizations to {vis_config['save_dir']}"
    )


def handle_visualize_history_command(args):
    """Handles 'visualize history' command."""
    print(f"Plotting training history from {args.history_file}...")

    if not os.path.exists(args.history_file):
        print(f"Error: History file not found at {args.history_file}")
        return

    try:
        with open(args.history_file, "r") as f:
            history = json.load(f)
    except Exception as e:
        print(f"Error loading or parsing history file: {e}")
        return

    if not all(k in history for k in ["train_loss", "val_miou"]):
        print(
            "Error: History file is missing required keys (e.g., 'train_loss', 'val_miou')."
        )
        return

    plot_training_history(
        history, save_dir=args.save_dir, run_id=args.run_id or "history_plot"
    )


def train_worker(rank, world_size, args):
    """Worker function for distributed training."""
    # Set random seed for this process
    set_seed(args.seed + rank)

    # Create configuration dictionary
    config = vars(args)
    config["run_id"] = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Create directories (only on main process)
    if rank == 0:
        for dir_path in [args.checkpoint_dir, args.log_dir, args.visualization_dir]:
            os.makedirs(dir_path, exist_ok=True)

    # Create full dataset instance for k-fold cross-validation
    if args.k_folds > 1:
        full_dataset = CityscapesDataset(
            data_root=args.data_root,
            split="train",
            image_transforms=None,  # Will be applied in train.py
            target_transforms=None,
        )

        # Create k-fold splits
        indices = np.arange(len(full_dataset))
        np.random.shuffle(indices)
        fold_size = len(indices) // args.k_folds
        fold_indices = [
            indices[i : i + fold_size] for i in range(0, len(indices), fold_size)
        ]

        # Train k models
        miou_scores = []
        for fold_idx in range(args.k_folds):
            val_indices = fold_indices[fold_idx]
            train_indices = np.concatenate(
                [fold_indices[i] for i in range(args.k_folds) if i != fold_idx]
            )

            miou = main_train_fold(
                fold_idx=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                full_dataset_instance_for_kfold=full_dataset,
                config=config,
                rank=rank,
                world_size=world_size,
            )
            if rank == 0:  # Only main process should append results
                miou_scores.append(miou)

        # Print results (only on main process)
        if rank == 0:
            print("\nCross-validation results:")
            for fold_idx, miou in enumerate(miou_scores):
                print(f"Fold {fold_idx + 1}: mIoU = {miou:.4f}")
            print(f"Mean mIoU: {np.mean(miou_scores):.4f} ± {np.std(miou_scores):.4f}")

    else:
        # Single training run
        miou = main_train_fold(
            fold_idx=0,
            train_indices=None,
            val_indices=None,
            full_dataset_instance_for_kfold=None,
            config=config,
            rank=rank,
            world_size=world_size,
        )
        if rank == 0:
            print(f"\nFinal mIoU: {miou:.4f}")


def main():
    args = parse_args()

    # Get number of available GPUs
    world_size = torch.cuda.device_count()

    if world_size > 1:
        print(f"Starting distributed training with {world_size} GPUs")
        mp.spawn(train_worker, args=(world_size, args), nprocs=world_size, join=True)
    else:
        print("Starting single GPU training")
        train_worker(0, 1, args)


if __name__ == "__main__":
    main()
