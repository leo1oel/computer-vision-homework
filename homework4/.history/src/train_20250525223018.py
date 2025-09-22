# src/train.py
import datetime
import json
import os
import time

import numpy as np  # 确保导入 numpy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset  # 导入 Subset
from torchvision import transforms as T
from tqdm import tqdm

from checkpoint_config import get_checkpoint_config

# Import from our project files
from dataset import CityscapesDataset
from model import DeepLabV3Plus, ImprovedUNet, UNet
from utils import (
    AverageMeter,
    calculate_iou_per_class,
    calculate_miou,
    load_checkpoint,
    save_checkpoint,
)


def cleanup_old_checkpoints(checkpoint_dir, fold_idx, keep_last=5):
    """
    Clean up old checkpoint files, keeping only the most recent ones.

    Args:
        checkpoint_dir (str): Directory containing checkpoints
        fold_idx (int): Fold index
        keep_last (int): Number of recent checkpoints to keep
    """
    import glob

    # Find all epoch checkpoints for this fold
    pattern = os.path.join(checkpoint_dir, f"fold_{fold_idx}_epoch_*.pth.tar")
    checkpoint_files = glob.glob(pattern)

    if len(checkpoint_files) <= keep_last:
        return  # Not enough files to clean up

    # Sort by epoch number
    def extract_epoch(filename):
        try:
            # Extract epoch number from filename like "fold_0_epoch_25.pth.tar"
            basename = os.path.basename(filename)
            epoch_str = basename.split("_epoch_")[1].split(".")[0]
            return int(epoch_str)
        except:
            return 0

    checkpoint_files.sort(key=extract_epoch)

    # Remove old files (keep only the last 'keep_last' files)
    files_to_remove = checkpoint_files[:-keep_last]

    for file_path in files_to_remove:
        try:
            os.remove(file_path)
            epoch_num = extract_epoch(file_path)
            print(f"🗑️  Cleaned up old checkpoint: epoch {epoch_num}")
        except OSError as e:
            print(f"⚠️  Could not remove {file_path}: {e}")


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""

    def __init__(self, alpha=1, gamma=2, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, ignore_index=self.ignore_index, reduction="none"
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class DiceLoss(nn.Module):
    """Dice Loss for better boundary segmentation"""

    def __init__(self, smooth=1, ignore_index=255):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        # Apply softmax to get probabilities
        inputs = F.softmax(inputs, dim=1)

        # Create mask for valid pixels
        valid_mask = targets != self.ignore_index

        dice_scores = []
        for i in range(inputs.shape[1]):  # For each class
            input_flat = inputs[:, i][valid_mask]
            target_flat = (targets == i)[valid_mask].float()

            intersection = (input_flat * target_flat).sum()
            dice = (2.0 * intersection + self.smooth) / (
                input_flat.sum() + target_flat.sum() + self.smooth
            )
            dice_scores.append(dice)

        return 1 - torch.stack(dice_scores).mean()


class CombinedLoss(nn.Module):
    """Combined Cross Entropy + Dice + Focal Loss"""

    def __init__(
        self, ce_weight=1.0, dice_weight=1.0, focal_weight=0.5, ignore_index=255
    ):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = DiceLoss(ignore_index=ignore_index)
        self.focal_loss = FocalLoss(ignore_index=ignore_index)

    def forward(self, inputs, targets):
        ce = self.ce_loss(inputs, targets)
        dice = self.dice_loss(inputs, targets)
        focal = self.focal_loss(inputs, targets)

        return self.ce_weight * ce + self.dice_weight * dice + self.focal_weight * focal


# Enhanced data augmentation
def get_training_transforms(img_height, img_width):
    """Get enhanced training transforms with data augmentation"""
    return T.Compose(
        [
            T.Resize(
                (img_height, img_width), interpolation=T.InterpolationMode.BILINEAR
            ),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_training_target_transforms(img_height, img_width):
    """Get target transforms for training"""
    return T.Compose(
        [
            T.Resize(
                (img_height, img_width), interpolation=T.InterpolationMode.NEAREST
            ),
        ]
    )


# CONFIG 字典保持不变，或者可以从 main.py 传入大部分配置
CONFIG = {
    "data_root": "dummy_cityscapes_data",
    "num_classes": CityscapesDataset.NUM_CLASSES,  # 应该与 dataset.py 中的 NUM_CLASSES 一致 (例如 19)
    "ignore_index": CityscapesDataset.CITYSCAPES_IGNORE_LABEL,
    "img_height": 256,
    "img_width": 512,
    "batch_size": 4,
    "epochs": 50,
    "learning_rate": 1e-4,
    "optimizer": "adamw",
    "weight_decay": 1e-5,
    "lr_scheduler_patience": 5,
    "lr_scheduler_factor": 0.1,
    "num_workers": 2,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "checkpoint_dir": "results/checkpoints",
    "log_dir": "results/logs",
    "seed": 42,
    "resume_checkpoint": None,
    "k_folds": 1,  # 默认为1，表示不使用 K-Fold
    "run_id": datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    # New parameters for ablation study
    "model_type": "unet",  # Options: "unet", "improved_unet", "deeplabv3plus"
    "loss_type": "ce",  # Options: "ce", "focal", "dice", "combined"
    "use_data_augmentation": True,
    "use_cosine_scheduler": False,
    "use_warmup": False,
    # Checkpoint configuration
    "checkpoint_strategy": "optimized",  # Options: "all", "optimized", "minimal"
}


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    epoch,
    num_epochs,
    config,
    history,
):
    """
    Trains the model for one epoch.
    """
    model.train()
    losses = AverageMeter()

    progress_bar = tqdm(
        train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]", leave=False
    )
    for i, (images, masks) in enumerate(progress_bar):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        losses.update(loss.item(), images.size(0))
        progress_bar.set_postfix(loss=f"{losses.avg:.4f}")

    # Store training loss in history
    history["train_loss"].append(losses.avg)
    return losses.avg


def validate(model, val_loader, criterion, device, config, history):
    """
    Validates the model on the validation set.
    """
    model.eval()
    losses = AverageMeter()

    all_preds_val = []
    all_trues_val = []

    progress_bar = tqdm(val_loader, desc="Validation", leave=False)
    with torch.no_grad():
        for images, masks in progress_bar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, masks)  # 如果验证集没有标签，这里会出错
            losses.update(loss.item(), images.size(0))

            preds = torch.argmax(outputs, dim=1)
            all_preds_val.append(preds.cpu())
            all_trues_val.append(masks.cpu())

            progress_bar.set_postfix(loss=f"{losses.avg:.4f}")

    if not all_preds_val:
        print("Warning: Validation loader was empty or produced no predictions.")
        return 0.0, 0.0

    all_preds_val_cat = torch.cat(all_preds_val, dim=0)
    all_trues_val_cat = torch.cat(all_trues_val, dim=0)

    iou_per_class, support_per_class = calculate_iou_per_class(
        all_preds_val_cat,
        all_trues_val_cat,
        config["num_classes"],
        config["ignore_index"],
    )
    miou = calculate_miou(iou_per_class, support_per_class, only_present_classes=True)

    # Store validation metrics in history
    history["val_loss"].append(losses.avg)
    history["val_miou"].append(miou)
    history["iou_per_class"].append(iou_per_class.tolist())

    return losses.avg, miou


def create_model(config):
    """Create model based on configuration"""
    model_type = config.get("model_type", "unet")
    n_channels = 3
    n_classes = config["num_classes"]

    if model_type == "unet":
        model = UNet(
            n_channels=n_channels, n_classes=n_classes, bilinear=False, base_c=64
        )
    elif model_type == "improved_unet":
        model = ImprovedUNet(
            n_channels=n_channels,
            n_classes=n_classes,
            bilinear=False,
            base_c=64,
            use_attention=True,
            use_residual=True,
        )
    elif model_type == "deeplabv3plus":
        model = DeepLabV3Plus(n_channels=n_channels, n_classes=n_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def create_loss_function(config):
    """Create loss function based on configuration"""
    loss_type = config.get("loss_type", "ce")
    ignore_index = config["ignore_index"]

    if loss_type == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    elif loss_type == "focal":
        return FocalLoss(ignore_index=ignore_index)
    elif loss_type == "dice":
        return DiceLoss(ignore_index=ignore_index)
    elif loss_type == "combined":
        return CombinedLoss(ignore_index=ignore_index)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def create_optimizer_and_scheduler(model, config):
    """Create optimizer and learning rate scheduler"""
    optimizer_type = config.get("optimizer", "adamw")
    learning_rate = config["learning_rate"]
    weight_decay = config["weight_decay"]

    if optimizer_type == "adamw":
        optimizer = optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    elif optimizer_type == "adam":
        optimizer = optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    elif optimizer_type == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=0.9,
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

    # Learning rate scheduler
    if config.get("use_cosine_scheduler", False):
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"]
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config["lr_scheduler_factor"],
            patience=config["lr_scheduler_patience"],
            verbose=True,
        )

    return optimizer, scheduler


# 修改函数签名以接收 full_dataset_instance
def main_train_fold(
    fold_idx, train_indices, val_indices, full_dataset_instance_for_kfold, config
):
    """
    Main training and validation logic for a single fold.
    If train_indices, val_indices, and full_dataset_instance_for_kfold are provided, uses K-Fold subsets.
    Otherwise, loads default 'train' and 'val' splits.
    """
    print(
        f"\n--- Train.py: Starting Fold {fold_idx + 1}/{config.get('k_folds', 1)} ---"
    )  # 使用 config.get 避免 KeyError
    device = torch.device(config["device"])

    # Initialize training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_miou": [],
        "iou_per_class": [],
        "learning_rates": [],
        "config": config.copy(),
    }

    # --- 1. Create Dataset and DataLoader for current fold ---
    # 这些变换将被用于默认加载（非K-Fold）或在 main.py 中创建 full_dataset_instance_for_kfold 时使用
    if config.get("use_data_augmentation", True):
        image_transforms = get_training_transforms(
            config["img_height"], config["img_width"]
        )
        target_transforms = get_training_target_transforms(
            config["img_height"], config["img_width"]
        )
    else:
        image_transforms = T.Compose(
            [
                T.Resize(
                    (config["img_height"], config["img_width"]),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        target_transforms = T.Compose(
            [
                T.Resize(
                    (config["img_height"], config["img_width"]),
                    interpolation=T.InterpolationMode.NEAREST,
                ),
            ]
        )

    # 检查是否为 K-Fold 模式并使用 Subset
    if (
        config.get("k_folds", 1) > 1
        and train_indices is not None
        and val_indices is not None
        and full_dataset_instance_for_kfold is not None
    ):
        print(
            f"Fold {fold_idx + 1}: Using K-Fold subsets. Train samples: {len(train_indices)}, Val samples: {len(val_indices)}"
        )

        # full_dataset_instance_for_kfold 应该已经在 main.py 中创建时应用了变换
        train_subset = Subset(full_dataset_instance_for_kfold, train_indices)
        val_subset = Subset(full_dataset_instance_for_kfold, val_indices)

        train_loader = DataLoader(
            train_subset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=config["num_workers"],
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
        )
        print(
            f"Train subset size: {len(train_subset)}, Val subset size: {len(val_subset)}"
        )
    else:
        # 单次运行或 K-Fold 参数未正确提供，则回退到加载默认的 'train' 和 'val' 分割
        if config.get("k_folds", 1) > 1:
            print(
                "Warning: K-Fold mode indicated, but indices or full dataset not provided. Falling back to default splits."
            )
        print("Loading default 'train' and 'val' splits.")

        train_dataset = CityscapesDataset(
            data_root=config["data_root"],
            split="train",
            image_transforms=image_transforms,  # 使用此处定义的变换
            target_transforms=target_transforms,
        )

        val_dataset = CityscapesDataset(
            data_root=config["data_root"],
            split="val",
            image_transforms=T.Compose(
                [
                    T.Resize(
                        (config["img_height"], config["img_width"]),
                        interpolation=T.InterpolationMode.BILINEAR,
                    ),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            ),  # 验证时不使用数据增强
            target_transforms=target_transforms,
        )

        if len(train_dataset) == 0 or len(val_dataset) == 0:
            print(
                f"Error: Empty dataset(s). Train: {len(train_dataset)}, Val: {len(val_dataset)}"
            )
            return 0.0

        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=config["num_workers"],
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
        )
        print(
            f"Train dataset size: {len(train_dataset)}, Val dataset size: {len(val_dataset)}"
        )

    # --- 2. Initialize Model ---
    model = create_model(config).to(device)
    print(
        f"Model: {config.get('model_type', 'unet')} with {model.count_parameters():,} parameters"
    )

    # --- 3. Initialize Loss Function ---
    criterion = create_loss_function(config)
    print(f"Loss function: {config.get('loss_type', 'ce')}")

    # --- 4. Initialize Optimizer and Scheduler ---
    optimizer, scheduler = create_optimizer_and_scheduler(model, config)
    print(f"Optimizer: {config.get('optimizer', 'adamw')}")

    # --- 5. Load checkpoint if resuming ---
    start_epoch = 0
    best_miou = 0.0
    if config.get("resume_checkpoint") and os.path.exists(config["resume_checkpoint"]):
        start_epoch, best_miou = load_checkpoint(
            config["resume_checkpoint"], model, optimizer, device
        )
        print(f"Resumed from epoch {start_epoch}, best MIoU: {best_miou:.4f}")

    # --- 6. Training Loop ---
    print("Starting training...")
    for epoch in range(start_epoch, config["epochs"]):
        epoch_start_time = time.time()

        # Training
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
            config["epochs"],
            config,
            history,
        )

        # Validation
        val_loss, val_miou = validate(
            model, val_loader, criterion, device, config, history
        )

        # Learning rate scheduling
        if config.get("use_cosine_scheduler", False):
            scheduler.step()
        else:
            scheduler.step(val_miou)  # ReduceLROnPlateau expects the metric

        # Store learning rate
        current_lr = optimizer.param_groups[0]["lr"]
        history["learning_rates"].append(current_lr)

        epoch_time = time.time() - epoch_start_time

        print(
            f"Epoch {epoch + 1}/{config['epochs']} - "
            f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
            f"Val MIoU: {val_miou:.4f}, LR: {current_lr:.2e}, Time: {epoch_time:.1f}s"
        )

        # Save checkpoint using configurable strategy
        is_best = val_miou > best_miou
        if is_best:
            best_miou = val_miou

        # Get checkpoint configuration
        checkpoint_config = get_checkpoint_config(
            config.get("checkpoint_strategy", "optimized")
        )

        # Determine if checkpoint should be saved
        should_save_regular, should_save_best = (
            checkpoint_config.should_save_checkpoint(epoch, config["epochs"], is_best)
        )

        best_checkpoint_path = os.path.join(
            config["checkpoint_dir"], f"fold_{fold_idx}_best.pth.tar"
        )

        checkpoint_data = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict()
            if hasattr(scheduler, "state_dict")
            else None,
            "best_miou": best_miou,
            "config": config,
            "history": history,
        }

        # Save checkpoint based on strategy
        if should_save_regular or should_save_best:
            # Always save regular checkpoint if needed
            if should_save_regular:
                checkpoint_path = os.path.join(
                    config["checkpoint_dir"], f"fold_{fold_idx}_epoch_{epoch}.pth.tar"
                )
            else:
                # If only saving best, use a temporary filename
                checkpoint_path = os.path.join(
                    config["checkpoint_dir"], f"fold_{fold_idx}_temp.pth.tar"
                )

            # Save checkpoint (will copy to best if is_best=True)
            save_checkpoint(
                checkpoint_data,
                should_save_best,  # is_best parameter
                checkpoint_path,  # regular checkpoint filename
                best_checkpoint_path,  # best model filename
            )

            # Print appropriate message
            if should_save_best:
                print(f"💾 Saved new best model (MIoU: {best_miou:.4f})")
            if should_save_regular:
                print(f"📁 Saved checkpoint for epoch {epoch}")

            # Clean up temporary file if it was created
            if not should_save_regular and os.path.exists(checkpoint_path):
                try:
                    os.remove(checkpoint_path)
                except OSError:
                    pass  # Ignore cleanup errors

        # Clean up old checkpoints if enabled
        if (
            hasattr(checkpoint_config, "cleanup_old")
            and checkpoint_config.cleanup_old
            and epoch > 10
        ):
            keep_last = getattr(checkpoint_config, "keep_last", 5)
            cleanup_old_checkpoints(
                config["checkpoint_dir"], fold_idx, keep_last=keep_last
            )

        # Save training history
        history_path = os.path.join(config["log_dir"], f"fold_{fold_idx}_history.json")
        with open(history_path, "w") as f:
            # Convert numpy arrays to lists for JSON serialization
            history_copy = history.copy()
            if "iou_per_class" in history_copy:
                history_copy["iou_per_class"] = [
                    iou.tolist() if hasattr(iou, "tolist") else iou
                    for iou in history_copy["iou_per_class"]
                ]
            json.dump(history_copy, f, indent=2)

    print(f"Training completed. Best MIoU: {best_miou:.4f}")
    return best_miou


# if __name__ == '__main__' 部分可以保持不变，因为它主要用于单文件测试
# 在实际项目中，训练通常由 main.py 触发
if __name__ == "__main__":
    # 此部分仅用于直接运行 train.py 进行测试，不涉及 main.py 的 K-Fold 逻辑
    print("Running train.py directly (for testing purposes - no K-Fold from main.py).")

    # 使用默认 CONFIG 进行单次训练/验证
    current_config = CONFIG.copy()
    current_config["num_classes"] = (
        CityscapesDataset.NUM_CLASSES
    )  # 确保与 dataset.py 同步
    current_config["ignore_index"] = CityscapesDataset.CITYSCAPES_IGNORE_LABEL

    torch.manual_seed(current_config["seed"])
    if current_config["device"] == "cuda":
        torch.cuda.manual_seed(current_config["seed"])
    np.random.seed(current_config["seed"])  # for KFold shuffle if used directly here

    os.makedirs(current_config["checkpoint_dir"], exist_ok=True)
    os.makedirs(current_config["log_dir"], exist_ok=True)

    # 对于直接运行，我们模拟 fold 0，不使用 K-Fold 的 Subset 逻辑
    # main_train_fold 的第四个参数 full_dataset_instance_for_kfold 为 None
    final_miou = main_train_fold(0, None, None, None, current_config)
    print("\n--- Direct Run Summary (train.py) ---")
    print(f"Best MIoU from single run: {final_miou:.4f}")
