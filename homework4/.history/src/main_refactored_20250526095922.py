# src/main_refactored.py
import argparse
import datetime
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from tqdm import tqdm

# Import from our project files
from dataset import CityscapesDataset
from network.modeling import (
    deeplabv3_mobilenet,
    deeplabv3_resnet50,
    deeplabv3_resnet101,
    deeplabv3plus_mobilenet,
    deeplabv3plus_resnet50,
    deeplabv3plus_resnet101,
)
from utils import AverageMeter, calculate_iou_per_class, calculate_miou, save_checkpoint


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""

    def __init__(self, alpha=1, gamma=2, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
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
        inputs = nn.functional.softmax(inputs, dim=1)
        valid_mask = targets != self.ignore_index

        dice_scores = []
        for i in range(inputs.shape[1]):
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


def get_training_transforms(img_height, img_width, use_augmentation=True):
    """Get training transforms with optional data augmentation"""
    if use_augmentation:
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
    else:
        return T.Compose(
            [
                T.Resize(
                    (img_height, img_width), interpolation=T.InterpolationMode.BILINEAR
                ),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )


def get_validation_transforms(img_height, img_width):
    """Get validation transforms"""
    return T.Compose(
        [
            T.Resize(
                (img_height, img_width), interpolation=T.InterpolationMode.BILINEAR
            ),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_target_transforms(img_height, img_width):
    """Get target transforms"""
    return T.Compose(
        [
            T.Resize(
                (img_height, img_width), interpolation=T.InterpolationMode.NEAREST
            ),
        ]
    )


def create_model(model_name, num_classes, output_stride=16, pretrained=True):
    """Create model based on model name"""
    model_dict = {
        "deeplabv3_resnet50": deeplabv3_resnet50,
        "deeplabv3_resnet101": deeplabv3_resnet101,
        "deeplabv3_mobilenet": deeplabv3_mobilenet,
        "deeplabv3plus_resnet50": deeplabv3plus_resnet50,
        "deeplabv3plus_resnet101": deeplabv3plus_resnet101,
        "deeplabv3plus_mobilenet": deeplabv3plus_mobilenet,
    }

    if model_name not in model_dict:
        raise ValueError(
            f"Model {model_name} not supported. Available models: {list(model_dict.keys())}"
        )

    return model_dict[model_name](
        num_classes=num_classes,
        output_stride=output_stride,
        pretrained_backbone=pretrained,
    )


def create_loss_function(loss_type, ignore_index=255):
    """Create loss function based on loss type"""
    if loss_type == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    elif loss_type == "focal":
        return FocalLoss(ignore_index=ignore_index)
    elif loss_type == "dice":
        return DiceLoss(ignore_index=ignore_index)
    elif loss_type == "combined":
        return CombinedLoss(ignore_index=ignore_index)
    else:
        raise ValueError(f"Loss type {loss_type} not supported")


def create_optimizer(model, optimizer_type, lr, weight_decay=1e-4):
    """Create optimizer"""
    if optimizer_type == "sgd":
        return optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    elif optimizer_type == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Optimizer {optimizer_type} not supported")


def create_scheduler(optimizer, scheduler_type, **kwargs):
    """Create learning rate scheduler"""
    if scheduler_type == "step":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get("step_size", 30),
            gamma=kwargs.get("gamma", 0.1),
        )
    elif scheduler_type == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=kwargs.get("T_max", 50)
        )
    elif scheduler_type == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=kwargs.get("patience", 5),
            factor=kwargs.get("factor", 0.1),
        )
    elif scheduler_type == "poly":
        return optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: (1 - epoch / kwargs.get("max_epochs", 50)) ** 0.9
        )
    else:
        raise ValueError(f"Scheduler {scheduler_type} not supported")


def train_one_epoch(
    model, train_loader, criterion, optimizer, device, epoch, num_epochs
):
    """Train the model for one epoch"""
    model.train()
    losses = AverageMeter()

    progress_bar = tqdm(
        train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]", leave=False
    )
    for images, masks in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses.update(loss.item(), images.size(0))
        progress_bar.set_postfix(loss=f"{losses.avg:.4f}")

    return losses.avg


def validate(model, val_loader, criterion, device, num_classes):
    """Validate the model"""
    model.eval()
    losses = AverageMeter()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, masks)

            losses.update(loss.item(), images.size(0))

            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(masks.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    iou_per_class = calculate_iou_per_class(
        all_preds, all_targets, num_classes, ignore_index=255
    )
    miou = calculate_miou(iou_per_class)

    return losses.avg, miou, iou_per_class


def train_fold(fold_idx, train_indices, val_indices, dataset, args):
    """Train a single fold"""
    print(f"\n=== Training Fold {fold_idx + 1}/{args.k_folds} ===")

    # Create data loaders
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Create model, loss, optimizer, scheduler
    model = create_model(
        args.model, args.num_classes, args.output_stride, args.pretrained
    )
    model = model.to(args.device)

    criterion = create_loss_function(args.loss_type, args.ignore_index)
    optimizer = create_optimizer(model, args.optimizer, args.lr, args.weight_decay)
    scheduler = create_scheduler(
        optimizer,
        args.scheduler,
        max_epochs=args.epochs,
        patience=args.patience,
        factor=args.factor,
    )

    # Training loop
    best_miou = 0.0
    history = {"train_loss": [], "val_loss": [], "val_miou": []}

    for epoch in range(args.epochs):
        # Train
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, args.device, epoch, args.epochs
        )

        # Validate
        val_loss, val_miou, val_iou_per_class = validate(
            model, val_loader, criterion, args.device, args.num_classes
        )

        # Update scheduler
        if args.scheduler == "plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        # Save history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(val_miou)

        # Save best model
        if val_miou > best_miou:
            best_miou = val_miou
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_miou": best_miou,
                "args": args,
                "fold": fold_idx,
            }
            save_path = os.path.join(
                args.checkpoint_dir, f"best_model_fold_{fold_idx}.pth"
            )
            save_checkpoint(checkpoint, save_path)

        print(
            f"Epoch {epoch + 1}/{args.epochs} - Train Loss: {train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val mIoU: {val_miou:.4f}"
        )

    return best_miou, history


def cross_validation_train(args):
    """Perform cross-validation training"""
    print(f"Starting {args.k_folds}-fold cross-validation")

    # Create dataset
    image_transforms = get_training_transforms(
        args.img_height, args.img_width, args.use_augmentation
    )
    target_transforms = get_target_transforms(args.img_height, args.img_width)

    dataset = CityscapesDataset(
        data_root=args.data_root,
        split="train",
        image_transforms=image_transforms,
        target_transforms=target_transforms,
    )

    # Create K-Fold splits
    kfold = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    indices = list(range(len(dataset)))

    fold_results = []
    all_histories = []

    for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(indices)):
        best_miou, history = train_fold(
            fold_idx, train_indices, val_indices, dataset, args
        )
        fold_results.append(best_miou)
        all_histories.append(history)

    # Calculate cross-validation statistics
    mean_miou = np.mean(fold_results)
    std_miou = np.std(fold_results)

    print("\n=== Cross-Validation Results ===")
    print(f"Fold mIoUs: {fold_results}")
    print(f"Mean mIoU: {mean_miou:.4f} ± {std_miou:.4f}")

    # Save results
    cv_results = {
        "fold_results": fold_results,
        "mean_miou": mean_miou,
        "std_miou": std_miou,
        "args": vars(args),
        "histories": all_histories,
    }

    results_path = os.path.join(args.log_dir, f"cv_results_{args.run_id}.json")
    with open(results_path, "w") as f:
        json.dump(cv_results, f, indent=2, default=str)

    return cv_results


def ablation_study(args):
    """Perform ablation study"""
    print("Starting ablation study")

    # Define ablation configurations
    ablation_configs = [
        # Model ablations
        {"model": "deeplabv3_resnet50", "name": "DeepLabV3-ResNet50"},
        {"model": "deeplabv3plus_resnet50", "name": "DeepLabV3Plus-ResNet50"},
        {"model": "deeplabv3plus_resnet101", "name": "DeepLabV3Plus-ResNet101"},
        {"model": "deeplabv3plus_mobilenet", "name": "DeepLabV3Plus-MobileNet"},
        # Loss function ablations
        {"loss_type": "ce", "name": "CrossEntropy"},
        {"loss_type": "focal", "name": "FocalLoss"},
        {"loss_type": "dice", "name": "DiceLoss"},
        {"loss_type": "combined", "name": "CombinedLoss"},
        # Data augmentation ablations
        {"use_augmentation": True, "name": "WithAugmentation"},
        {"use_augmentation": False, "name": "WithoutAugmentation"},
        # Optimizer ablations
        {"optimizer": "sgd", "name": "SGD"},
        {"optimizer": "adam", "name": "Adam"},
        {"optimizer": "adamw", "name": "AdamW"},
        # Scheduler ablations
        {"scheduler": "step", "name": "StepLR"},
        {"scheduler": "cosine", "name": "CosineAnnealingLR"},
        {"scheduler": "plateau", "name": "ReduceLROnPlateau"},
        {"scheduler": "poly", "name": "PolyLR"},
    ]

    ablation_results = []

    for config in ablation_configs:
        print(f"\n=== Ablation: {config['name']} ===")

        # Create modified args
        ablation_args = argparse.Namespace(**vars(args))
        for key, value in config.items():
            if key != "name":
                setattr(ablation_args, key, value)

        ablation_args.run_id = f"{args.run_id}_ablation_{config['name']}"
        ablation_args.k_folds = 3  # Use 3-fold for faster ablation

        # Run cross-validation for this configuration
        cv_results = cross_validation_train(ablation_args)

        result = {
            "config": config,
            "mean_miou": cv_results["mean_miou"],
            "std_miou": cv_results["std_miou"],
            "fold_results": cv_results["fold_results"],
        }
        ablation_results.append(result)

    # Save ablation results
    ablation_path = os.path.join(args.log_dir, f"ablation_results_{args.run_id}.json")
    with open(ablation_path, "w") as f:
        json.dump(ablation_results, f, indent=2, default=str)

    # Print summary
    print("\n=== Ablation Study Summary ===")
    for result in ablation_results:
        print(
            f"{result['config']['name']}: {result['mean_miou']:.4f} ± {result['std_miou']:.4f}"
        )

    return ablation_results


def main():
    parser = argparse.ArgumentParser(
        description="DeepLabV3Plus Training with Cross-Validation and Ablation Study"
    )

    # Data arguments
    parser.add_argument(
        "--data_root",
        type=str,
        default="dummy_cityscapes_data",
        help="Path to dataset root",
    )
    parser.add_argument("--num_classes", type=int, default=19, help="Number of classes")
    parser.add_argument(
        "--ignore_index",
        type=int,
        default=255,
        help="Ignore index for loss calculation",
    )
    parser.add_argument(
        "--img_height", type=int, default=256, help="Input image height"
    )
    parser.add_argument("--img_width", type=int, default=512, help="Input image width")

    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        default="deeplabv3plus_resnet50",
        choices=[
            "deeplabv3_resnet50",
            "deeplabv3_resnet101",
            "deeplabv3_mobilenet",
            "deeplabv3plus_resnet50",
            "deeplabv3plus_resnet101",
            "deeplabv3plus_mobilenet",
        ],
        help="Model architecture",
    )
    parser.add_argument(
        "--output_stride", type=int, default=16, choices=[8, 16], help="Output stride"
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        default=True,
        help="Use pretrained backbone",
    )

    # Training arguments
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["sgd", "adam", "adamw"],
        help="Optimizer",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="plateau",
        choices=["step", "cosine", "plateau", "poly"],
        help="Learning rate scheduler",
    )
    parser.add_argument(
        "--patience", type=int, default=5, help="Patience for ReduceLROnPlateau"
    )
    parser.add_argument(
        "--factor", type=float, default=0.1, help="Factor for ReduceLROnPlateau"
    )

    # Loss arguments
    parser.add_argument(
        "--loss_type",
        type=str,
        default="combined",
        choices=["ce", "focal", "dice", "combined"],
        help="Loss function type",
    )

    # Data augmentation arguments
    parser.add_argument(
        "--use_augmentation",
        action="store_true",
        default=True,
        help="Use data augmentation",
    )

    # Cross-validation arguments
    parser.add_argument(
        "--k_folds", type=int, default=5, help="Number of folds for cross-validation"
    )

    # Ablation study arguments
    parser.add_argument(
        "--ablation_study", action="store_true", help="Perform ablation study"
    )

    # System arguments
    parser.add_argument(
        "--num_workers", type=int, default=2, help="Number of data loading workers"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )

    # Output arguments
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="results/checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--log_dir", type=str, default="results/logs", help="Directory to save logs"
    )
    parser.add_argument(
        "--run_id", type=str, default=None, help="Run ID for this experiment"
    )

    args = parser.parse_args()

    # Set run ID if not provided
    if args.run_id is None:
        args.run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create output directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    print(f"Arguments: {vars(args)}")

    if args.ablation_study:
        ablation_study(args)
    else:
        cross_validation_train(args)


if __name__ == "__main__":
    main()
