# src/main.py
import argparse
import json
import os

import numpy as np
import torch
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
from visualize import (
    plot_training_history,
    visualize_segmentation,
)  # mask_to_rgb, denormalize_image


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
        kfold_image_transforms = T.Compose([
            T.Resize(
                (train_config["img_height"], train_config["img_width"]),
                interpolation=T.InterpolationMode.BILINEAR,
            ),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        kfold_target_transforms = T.Compose([
            T.Resize(
                (train_config["img_height"], train_config["img_width"]),
                interpolation=T.InterpolationMode.NEAREST,
            ),
        ])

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

    image_transforms = T.Compose([
        T.Resize((img_h, img_w), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    target_transforms = T.Compose([
        T.Resize((img_h, img_w), interpolation=T.InterpolationMode.NEAREST),
    ])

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


def main():
    parser = argparse.ArgumentParser(
        description="Cityscapes Semantic Segmentation Project Main Orchestrator."
    )
    subparsers = parser.add_subparsers(
        dest="command", help="Available commands", required=True
    )

    # --- Train Sub-parser ---
    train_p = subparsers.add_parser(
        "train", help="Train a new model or resume training."
    )
    train_p.add_argument("--data_root", type=str, help="Path to Cityscapes dataset.")
    train_p.add_argument("--epochs", type=int, help="Number of training epochs.")
    train_p.add_argument("--batch_size", type=int, help="Batch size.")
    train_p.add_argument("--lr", type=float, help="Learning rate.")
    train_p.add_argument(
        "--optimizer", type=str, choices=["adam", "adamw", "sgd"], help="Optimizer."
    )
    train_p.add_argument("--weight_decay", type=float, help="Weight decay.")
    train_p.add_argument("--img_height", type=int, help="Image height.")
    train_p.add_argument("--img_width", type=int, help="Image width.")
    train_p.add_argument(
        "--num_classes",
        type=int,
        help="Number of classes (e.g., 19 for Cityscapes). Overrides dataset default.",
    )
    train_p.add_argument(
        "--k_folds", type=int, help="Number of K-Folds for CV. Default: 1 (no CV)."
    )
    train_p.add_argument("--seed", type=int, help="Random seed.")
    train_p.add_argument("--device", type=str, help="Device ('cuda' or 'cpu').")
    train_p.add_argument(
        "--checkpoint_dir", type=str, help="Directory to save checkpoints."
    )
    train_p.add_argument("--log_dir", type=str, help="Directory to save logs.")
    train_p.add_argument(
        "--resume_checkpoint",
        type=str,
        help="Path to checkpoint to resume training from.",
    )
    train_p.set_defaults(func=handle_train_command)

    # --- Evaluate Sub-parser ---
    eval_p = subparsers.add_parser("evaluate", help="Evaluate a trained model.")
    eval_p.add_argument("--data_root", type=str, help="Path to Cityscapes dataset.")
    eval_p.add_argument(
        "--checkpoint_path", type=str, required=True, help="Path to model checkpoint."
    )
    eval_p.add_argument(
        "--eval_split",
        type=str,
        choices=["train", "val", "test"],
        help="Dataset split.",
    )
    eval_p.add_argument("--batch_size", type=int, help="Batch size.")
    eval_p.add_argument(
        "--num_classes",
        type=int,
        help="Number of classes. Overrides checkpoint/dataset default.",
    )
    eval_p.add_argument("--device", type=str, help="Device.")
    eval_p.set_defaults(func=handle_evaluate_command)

    # --- Visualize Sub-parser ---
    viz_p = subparsers.add_parser("visualize", help="Visualization utilities.")
    viz_subparsers = viz_p.add_subparsers(
        dest="viz_command", help="Visualization type", required=True
    )

    viz_res_p = viz_subparsers.add_parser(
        "results", help="Visualize segmentation predictions."
    )
    viz_res_p.add_argument(
        "--data_root", type=str, required=True, help="Path to Cityscapes dataset."
    )
    viz_res_p.add_argument(
        "--checkpoint_path", type=str, required=True, help="Path to model checkpoint."
    )
    viz_res_p.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split.",
    )
    viz_res_p.add_argument(
        "--num_samples", type=int, default=5, help="Number of samples."
    )
    viz_res_p.add_argument(
        "--save_dir",
        type=str,
        default="results/visualizations/predictions",
        help="Save directory.",
    )
    viz_res_p.add_argument("--img_height", type=int, help="Image height (optional).")
    viz_res_p.add_argument("--img_width", type=int, help="Image width (optional).")
    viz_res_p.add_argument(
        "--num_classes",
        type=int,
        help="Number of classes. Overrides checkpoint/dataset default.",
    )
    viz_res_p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device.",
    )
    viz_res_p.set_defaults(func=handle_visualize_results_command)

    viz_hist_p = viz_subparsers.add_parser(
        "history", help="Plot training history curves."
    )
    viz_hist_p.add_argument(
        "--history_file",
        type=str,
        required=True,
        help="Path to training history JSON file.",
    )
    viz_hist_p.add_argument(
        "--save_dir",
        type=str,
        default="results/visualizations/history",
        help="Save directory.",
    )
    viz_hist_p.add_argument(
        "--run_id", type=str, help="Optional run ID for plot titles/filenames."
    )
    viz_hist_p.set_defaults(func=handle_visualize_history_command)

    args = parser.parse_args()

    # 在调用 args.func 之前，确保 CityscapesDataset.NUM_CLASSES 是最新的
    # 这对于那些依赖 TRAIN_DEFAULT_CONFIG 或 DEFAULT_EVAL_CONFIG 的命令很重要
    # （尽管在每个 handle_xxx_command 函数内部也尝试更新了）
    if hasattr(args, "num_classes") and args.num_classes is not None:
        print(
            f"Command line specified num_classes: {args.num_classes}. This will be used if applicable by the command."
        )
    else:
        print(f"Using num_classes from dataset.py: {CityscapesDataset.NUM_CLASSES}")

    args.func(args)


if __name__ == "__main__":
    main()
