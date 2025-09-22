# src/train.py
import datetime
import os
import time
from pathlib import Path

import numpy as np  # 确保导入 numpy
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms as T
from tqdm import tqdm

# Import from our project files
from dataset import CityscapesDataset
from model import UNet
from utils import (
    AverageMeter,
    calculate_iou_per_class,
    calculate_miou,
    load_checkpoint,
    save_checkpoint,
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
}


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )
        return 1 - dice


class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, ignore_index=255):
        super(CombinedLoss, self).__init__()
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = DiceLoss()

    def forward(self, pred, target):
        ce_loss = self.ce_loss(pred, target)
        dice_loss = self.dice_loss(pred, target)
        return self.alpha * ce_loss + (1 - self.alpha) * dice_loss


def get_lr_scheduler(optimizer, config):
    if config["lr_scheduler"] == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"], eta_min=config["min_lr"]
        )
    elif config["lr_scheduler"] == "reduce_on_plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config["lr_scheduler_factor"],
            patience=config["lr_scheduler_patience"],
            verbose=True,
        )
    else:
        return None


def train_one_epoch(
    model, train_loader, criterion, optimizer, device, epoch, num_epochs, config, writer
):
    """
    Trains the model for one epoch.
    """
    model.train()
    losses = AverageMeter()
    learning_rates = AverageMeter()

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

        # Gradient clipping
        if config["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])

        optimizer.step()

        losses.update(loss.item(), images.size(0))
        learning_rates.update(optimizer.param_groups[0]["lr"])

        # Log to tensorboard
        if i % config["log_interval"] == 0:
            writer.add_scalar(
                "Loss/train_step", loss.item(), epoch * len(train_loader) + i
            )
            writer.add_scalar(
                "LR/train_step",
                optimizer.param_groups[0]["lr"],
                epoch * len(train_loader) + i,
            )

        progress_bar.set_postfix(loss=f"{losses.avg:.4f}")

    # Log epoch metrics
    writer.add_scalar("Loss/train_epoch", losses.avg, epoch)
    writer.add_scalar("LR/train_epoch", learning_rates.avg, epoch)

    return losses.avg


def validate(model, val_loader, criterion, device, config, epoch, writer):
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
            loss = criterion(outputs, masks)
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

    # Log validation metrics
    writer.add_scalar("Loss/val", losses.avg, epoch)
    writer.add_scalar("Metrics/mIoU", miou, epoch)

    # Log per-class IoU
    for i, iou in enumerate(iou_per_class):
        if not np.isnan(iou):
            writer.add_scalar(f"IoU/class_{i}", iou, epoch)

    return losses.avg, miou


def setup_distributed(rank, world_size):
    """Initialize distributed training."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup_distributed():
    """Clean up distributed training."""
    dist.destroy_process_group()


def main_train_fold(
    fold_idx,
    train_indices,
    val_indices,
    full_dataset_instance_for_kfold,
    config,
    rank=None,
    world_size=None,
):
    """
    Main training and validation logic for a single fold.
    If train_indices, val_indices, and full_dataset_instance_for_kfold are provided, uses K-Fold subsets.
    Otherwise, loads default 'train' and 'val' splits.
    """
    print(
        f"\n--- Train.py: Starting Fold {fold_idx + 1}/{config.get('k_folds', 1)} ---"
    )

    # Setup distributed training if rank is provided
    is_distributed = rank is not None and world_size is not None
    if is_distributed:
        setup_distributed(rank, world_size)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device(config["device"])

    # Create experiment directory (only on main process)
    if not is_distributed or rank == 0:
        exp_dir = Path(config["log_dir"]) / f"fold_{fold_idx + 1}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(exp_dir))
    else:
        writer = None

    # Data augmentation
    image_transforms = T.Compose(
        [
            T.Resize((config["img_height"], config["img_width"])),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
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

    # Create datasets and dataloaders
    if (
        config.get("k_folds", 1) > 1
        and train_indices is not None
        and val_indices is not None
        and full_dataset_instance_for_kfold is not None
    ):
        train_subset = Subset(full_dataset_instance_for_kfold, train_indices)
        val_subset = Subset(full_dataset_instance_for_kfold, val_indices)

        # Create distributed samplers if using distributed training
        train_sampler = DistributedSampler(train_subset) if is_distributed else None
        val_sampler = (
            DistributedSampler(val_subset, shuffle=False) if is_distributed else None
        )

        train_loader = DataLoader(
            train_subset,
            batch_size=config["batch_size"],
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=config["num_workers"],
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=config["batch_size"],
            shuffle=False,
            sampler=val_sampler,
            num_workers=config["num_workers"],
            pin_memory=True,
        )
    else:
        train_dataset = CityscapesDataset(
            data_root=config["data_root"],
            split="train",
            image_transforms=image_transforms,
            target_transforms=target_transforms,
        )
        val_dataset = CityscapesDataset(
            data_root=config["data_root"],
            split="val",
            image_transforms=image_transforms,
            target_transforms=target_transforms,
        )

        # Create distributed samplers if using distributed training
        train_sampler = DistributedSampler(train_dataset) if is_distributed else None
        val_sampler = (
            DistributedSampler(val_dataset, shuffle=False) if is_distributed else None
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=config["num_workers"],
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            sampler=val_sampler,
            num_workers=config["num_workers"],
            pin_memory=True,
        )

    # Initialize model
    model = UNet(n_channels=3, n_classes=config["num_classes"], base_c=64).to(device)

    # Wrap model with DDP if using distributed training
    if is_distributed:
        model = DDP(model, device_ids=[rank])

    criterion = CombinedLoss(
        alpha=config["loss_alpha"], ignore_index=config["ignore_index"]
    ).to(device)

    if config["optimizer"].lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
    elif config["optimizer"].lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
    else:
        raise ValueError(f"Optimizer {config['optimizer']} not supported.")

    scheduler = get_lr_scheduler(optimizer, config)

    start_epoch = 0
    best_miou_fold = 0.0

    # Create checkpoint directory (only on main process)
    if not is_distributed or rank == 0:
        fold_checkpoint_dir = os.path.join(
            config["checkpoint_dir"], f"fold_{fold_idx + 1}"
        )
        os.makedirs(fold_checkpoint_dir, exist_ok=True)

    # Load checkpoint if provided
    if config.get("resume_checkpoint") and os.path.exists(config["resume_checkpoint"]):
        if not is_distributed or rank == 0:
            print(f"Resuming training from checkpoint: {config['resume_checkpoint']}")
        start_epoch, best_miou_fold = load_checkpoint(
            config["resume_checkpoint"], model, optimizer, device=device
        )

    history = {"train_loss": [], "val_loss": [], "val_miou": []}

    if not is_distributed or rank == 0:
        print(
            f"Starting training for {config['epochs'] - start_epoch} epochs on device: {device}"
        )

    for epoch in range(start_epoch, config["epochs"]):
        if is_distributed:
            train_sampler.set_epoch(epoch)

        epoch_start_time = time.time()

        train_loss_epoch = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
            config["epochs"],
            config,
            writer if not is_distributed or rank == 0 else None,
        )

        val_loss_epoch, val_miou_epoch = validate(
            model,
            val_loader,
            criterion,
            device,
            config,
            epoch,
            writer if not is_distributed or rank == 0 else None,
        )

        if not is_distributed or rank == 0:
            history["train_loss"].append(train_loss_epoch)
            history["val_loss"].append(val_loss_epoch)
            history["val_miou"].append(val_miou_epoch)

            epoch_duration = time.time() - epoch_start_time
            print(
                f"Fold {fold_idx + 1}/{config.get('k_folds', 1)} - Epoch {epoch + 1}/{config['epochs']} - "
                f"Train Loss: {train_loss_epoch:.4f}, Val Loss: {val_loss_epoch:.4f}, Val MIoU: {val_miou_epoch:.4f} - "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} - Time: {epoch_duration:.2f}s"
            )

        # Update learning rate
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_miou_epoch)
            else:
                scheduler.step()

        # Save checkpoint (only on main process)
        if not is_distributed or rank == 0:
            is_best = val_miou_epoch > best_miou_fold
            if is_best:
                best_miou_fold = val_miou_epoch

            checkpoint_data = {
                "epoch": epoch,
                "state_dict": model.module.state_dict()
                if is_distributed
                else model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_miou": best_miou_fold,
                "config": config,
            }
            save_checkpoint(
                checkpoint_data,
                is_best,
                filename=os.path.join(fold_checkpoint_dir, "checkpoint_last.pth.tar"),
                best_filename=os.path.join(fold_checkpoint_dir, "model_best.pth.tar"),
            )

    # Save training history (only on main process)
    if not is_distributed or rank == 0:
        history_log_dir = os.path.join(config["log_dir"], f"fold_{fold_idx + 1}")
        os.makedirs(history_log_dir, exist_ok=True)
        history_file_path = os.path.join(
            history_log_dir, f"training_history_fold_{fold_idx + 1}.json"
        )
        try:
            with open(history_file_path, "w") as f:
                serializable_history = {
                    k: [float(item) for item in v]
                    if isinstance(v, list)
                    and v
                    and isinstance(v[0], (np.float32, np.float64))
                    else v
                    for k, v in history.items()
                }
                json.dump(serializable_history, f, indent=4)
            print(
                f"Training history for fold {fold_idx + 1} saved to {history_file_path}"
            )
        except Exception as e:
            print(f"Error saving history for fold {fold_idx + 1}: {e}")

        print(
            f"Finished training for fold {fold_idx + 1}. Best Val MIoU: {best_miou_fold:.4f}"
        )
        if writer is not None:
            writer.close()

    # Cleanup distributed training
    if is_distributed:
        cleanup_distributed()

    return best_miou_fold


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
