# src/utils.py
import os
import random

import numpy as np
import torch


def calculate_iou_per_class(pred_masks, true_masks, num_classes, ignore_index=255):
    """
    Calculates Intersection over Union (IoU) for each class.

    Args:
        pred_masks (torch.Tensor or np.ndarray): Predicted segmentation masks.
            Shape: (N, H, W) where N is batch size. Values are class indices.
        true_masks (torch.Tensor or np.ndarray): Ground truth segmentation masks.
            Shape: (N, H, W). Values are class indices.
        num_classes (int): Total number of classes.
        ignore_index (int, optional): Label to ignore in IoU calculation. Defaults to 255.

    Returns:
        np.ndarray: Array of IoU scores for each class. Shape: (num_classes,).
                    Returns np.nan for classes not present in true_masks.
        np.ndarray: Array of support (number of pixels) for each class in true_masks.
                    Shape: (num_classes,).
    """
    if isinstance(pred_masks, torch.Tensor):
        pred_masks = pred_masks.cpu().numpy()
    if isinstance(true_masks, torch.Tensor):
        true_masks = true_masks.cpu().numpy()

    # Flatten the masks
    pred_masks_flat = pred_masks.flatten()
    true_masks_flat = true_masks.flatten()

    # Create a mask to ignore specified index
    valid_mask = true_masks_flat != ignore_index
    pred_masks_flat = pred_masks_flat[valid_mask]
    true_masks_flat = true_masks_flat[valid_mask]

    iou_per_class = np.full(num_classes, np.nan, dtype=float)
    support_per_class = np.zeros(num_classes, dtype=int)

    for cls_id in range(num_classes):
        pred_inds = pred_masks_flat == cls_id
        target_inds = true_masks_flat == cls_id

        intersection = np.logical_and(pred_inds, target_inds).sum()
        union = np.logical_or(pred_inds, target_inds).sum()

        support_per_class[cls_id] = target_inds.sum()

        if union > 0:
            iou_per_class[cls_id] = float(intersection) / union
        elif (
            support_per_class[cls_id] == 0 and intersection == 0
        ):  # Class not in GT and not predicted
            iou_per_class[cls_id] = (
                np.nan
            )  # Or 1.0 if you prefer, but NaN indicates absence
        # If union is 0 but target_inds.sum() > 0, it means class is in GT but not predicted at all (IoU=0)
        # This is handled by the default np.nan unless intersection is also 0.
        # If union is 0 and target_inds.sum() is 0, it means the class is not present in GT.
        # If intersection is 0 and union is 0 (because pred_inds and target_inds are both all False),
        # this means the class is not present in GT and not predicted.

    return iou_per_class, support_per_class


def calculate_miou(iou_per_class, support_per_class=None, only_present_classes=True):
    """
    Calculates Mean Intersection over Union (MIoU).

    Args:
        iou_per_class (np.ndarray): Array of IoU scores for each class.
        support_per_class (np.ndarray, optional): Array of support for each class.
            If provided and only_present_classes is True, MIoU is calculated
            only over classes with support > 0.
        only_present_classes (bool): If True and support_per_class is provided,
                                     calculate mIoU only for classes present in the ground truth.
                                     Otherwise, average over all classes (NaNs will be ignored by np.nanmean).

    Returns:
        float: Mean IoU score.
    """
    if only_present_classes and support_per_class is not None:
        present_classes_mask = support_per_class > 0
        # Also ensure IoU is not NaN for these present classes,
        # though calculate_iou_per_class should handle this.
        valid_iou_scores = iou_per_class[
            present_classes_mask & ~np.isnan(iou_per_class)
        ]
        if len(valid_iou_scores) == 0:
            return 0.0  # Or np.nan, depending on desired behavior if no valid classes
        miou = np.mean(valid_iou_scores)

    else:
        # np.nanmean conveniently ignores NaN values in the mean calculation.
        # This is useful if some classes are never present in the dataset subset.
        miou = np.nanmean(iou_per_class)
        if np.isnan(miou):  # If all IoUs were NaN
            return 0.0

    return miou


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(
    state, is_best, filename="checkpoint.pth.tar", best_filename="model_best.pth.tar"
):
    """
    Saves model checkpoint.
    Args:
        state (dict): Contains model's state_dict, optimizer_state_dict, epoch, etc.
        is_best (bool): True if this is the best model seen so far.
        filename (str): Filename for the checkpoint.
        best_filename (str): Filename for the best model.
    """
    torch.save(state, filename)
    if is_best:
        import shutil

        shutil.copyfile(filename, best_filename)
        print(f"Saved new best model to {best_filename}")


def load_checkpoint(checkpoint_path, model, optimizer=None, device="cuda"):
    """
    Loads model checkpoint.
    Args:
        checkpoint_path (str): Path to the checkpoint file.
        model (torch.nn.Module): Model to load state into.
        optimizer (torch.optim.Optimizer, optional): Optimizer to load state into.
        device (str): Device to load checkpoint to ('cuda' or 'cpu').

    Returns:
        int: Start epoch.
        float: Best mIoU recorded.
    """
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint file not found: {checkpoint_path}")
        return 0, 0.0  # Default start epoch and best mIoU

    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["state_dict"])

    start_epoch = 0
    best_miou = 0.0

    if optimizer and "optimizer" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
        except ValueError as e:
            print(
                f"Warning: Could not load optimizer state, possibly due to parameter group mismatch: {e}"
            )
            print("Optimizer state will not be restored.")

    if "epoch" in checkpoint:
        start_epoch = checkpoint["epoch"] + 1  # Start from next epoch

    if "best_miou" in checkpoint:
        best_miou = checkpoint["best_miou"]

    print(
        f"Loaded checkpoint from epoch {checkpoint.get('epoch', -1)}, best mIoU: {best_miou:.4f}"
    )
    return start_epoch, best_miou


def set_seed(seed):
    """
    Set random seed for reproducibility.
    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    # --- Test MIoU Calculation ---
    print("--- Testing MIoU Calculation ---")
    # Example: 3 classes (0, 1, 2), ignore_index = 255
    num_classes_test = 3
    ignore_label_test = 255

    # Batch of 2 predicted masks (2x3x3)
    # Image 1:
    # [[0, 1, 255],
    #  [1, 1, 0],
    #  [0, 2, 2]]
    # Image 2:
    # [[1, 1, 1],
    #  [0, 255, 0],
    #  [2, 2, 255]]
    preds_test = torch.tensor(
        [
            [[0, 1, ignore_label_test], [1, 1, 0], [0, 2, 2]],
            [[1, 1, 1], [0, ignore_label_test, 0], [2, 2, ignore_label_test]],
        ],
        dtype=torch.long,
    )

    # Batch of 2 true masks (2x3x3)
    # Image 1:
    # [[0, 0, 255],
    #  [1, 1, 1],
    #  [2, 2, 2]]
    # Image 2:
    # [[1, 1, 0],
    #  [0, 255, 0],
    #  [2, 1, 255]]
    trues_test = torch.tensor(
        [
            [[0, 0, ignore_label_test], [1, 1, 1], [2, 2, 2]],
            [[1, 1, 0], [0, ignore_label_test, 0], [2, 1, ignore_label_test]],
        ],
        dtype=torch.long,
    )

    print("Preds:\n", preds_test)
    print("Trues:\n", trues_test)

    iou_scores, support = calculate_iou_per_class(
        preds_test, trues_test, num_classes_test, ignore_label_test
    )

    print(f"\nIoU per class (ignoring {ignore_label_test}):")
    for i, iou in enumerate(iou_scores):
        print(f"Class {i}: IoU = {iou:.4f}, Support = {support[i]}")

    # Expected for class 0 (after filtering ignore_label):
    # Preds flat: [0, 1, 1, 1, 0, 0, 2, 2,  1, 1, 1, 0, 0, 2, 2]
    # Trues flat: [0, 0, 1, 1, 1, 2, 2, 2,  1, 1, 0, 0, 0, 2, 1]
    # Valid mask: where trues_test is not 255
    # Valid preds: [0,1,1,1,0,0,2,2,  1,1,1,0,0,2,2] (15 elements)
    # Valid trues: [0,0,1,1,1,2,2,2,  1,1,0,0,0,2,1] (15 elements)

    # Class 0:
    # Pred: [T,F,F,F,T,T,F,F,  F,F,F,T,T,F,F] (4 Trues)
    # True: [T,T,F,F,F,F,F,F,  F,F,T,T,T,F,F] (5 Trues)
    # Intersection: pred_0 & true_0 = [T,F,F,F,F,F,F,F,  F,F,F,T,T,F,F] -> 3
    # Union: pred_0 | true_0 =      [T,T,F,F,T,T,F,F,  F,F,T,T,T,F,F] -> 6
    # IoU_0 = 3/6 = 0.5

    # Class 1:
    # Pred: [F,T,T,T,F,F,F,F,  T,T,T,F,F,F,F] (6 Trues)
    # True: [F,F,T,T,T,F,F,F,  T,T,F,F,F,F,T] (6 Trues)
    # Intersection: pred_1 & true_1 = [F,F,T,T,F,F,F,F,  T,T,F,F,F,F,F] -> 4
    # Union: pred_1 | true_1 =      [F,T,T,T,F,F,F,F,  T,T,T,F,F,F,T] -> 8
    # IoU_1 = 4/8 = 0.5

    # Class 2:
    # Pred: [F,F,F,F,F,F,T,T,  F,F,F,F,F,T,T] (4 Trues)
    # True: [F,F,F,F,F,T,T,T,  F,F,F,F,F,T,F] (4 Trues)
    # Intersection: pred_2 & true_2 = [F,F,F,F,F,F,T,T,  F,F,F,F,F,T,F] -> 3
    # Union: pred_2 | true_2 =      [F,F,F,F,F,T,T,T,  F,F,F,F,F,T,T] -> 5
    # IoU_2 = 3/5 = 0.6

    # Expected IoUs: [0.5, 0.5, 0.6]
    # Expected Support: [5, 6, 4] (count of each class in true_masks_flat after filtering ignore_index)

    miou_val_all = calculate_miou(iou_scores, support, only_present_classes=False)
    miou_val_present = calculate_miou(iou_scores, support, only_present_classes=True)

    print(
        f"\nMIoU (averaged over all defined classes, NaN ignored): {miou_val_all:.4f}"
    )  # (0.5+0.5+0.6)/3 = 0.5333
    print(
        f"MIoU (averaged over present classes in GT): {miou_val_present:.4f}"
    )  # Same here as all classes are present.

    # Test with a class not present in GT
    num_classes_test_2 = 4  # class 3 is not in GT
    iou_scores_2 = np.array([0.5, 0.5, 0.6, np.nan])  # Class 3 IoU is NaN
    support_2 = np.array([5, 6, 4, 0])  # Class 3 support is 0

    miou_val_all_2 = calculate_miou(iou_scores_2, support_2, only_present_classes=False)
    miou_val_present_2 = calculate_miou(
        iou_scores_2, support_2, only_present_classes=True
    )
    print(
        f"\nMIoU (4 classes, class 3 absent, all classes avg): {miou_val_all_2:.4f}"
    )  # (0.5+0.5+0.6)/3 = 0.5333 (nanmean ignores nan)
    print(
        f"MIoU (4 classes, class 3 absent, present classes avg): {miou_val_present_2:.4f}"
    )  # (0.5+0.5+0.6)/3 = 0.5333

    # Test with a class present in GT but IoU is zero (e.g., all predictions wrong for that class)
    iou_scores_3 = np.array([0.5, 0.0, 0.6])
    support_3 = np.array([5, 2, 4])  # Class 1 is present but IoU is 0
    miou_val_present_3 = calculate_miou(
        iou_scores_3, support_3, only_present_classes=True
    )
    print(
        f"MIoU (class 1 IoU=0, present classes avg): {miou_val_present_3:.4f}"
    )  # (0.5+0.0+0.6)/3 = 0.3667

    # Test AverageMeter
    print("\n--- Testing AverageMeter ---")
    meter = AverageMeter()
    meter.update(10)
    meter.update(20)
    print(
        f"AvgMeter: val={meter.val}, avg={meter.avg}, count={meter.count}, sum={meter.sum}"
    )  # val=20, avg=15
    meter.reset()
    meter.update(5, n=2)
    meter.update(15, n=1)
    print(
        f"AvgMeter: val={meter.val}, avg={meter.avg}, count={meter.count}, sum={meter.sum}"
    )  # val=15, avg=8.333 (25/3)

    # Note: Checkpoint functions require 'os' and 'shutil' to be imported.
    # Add 'import os' and 'import shutil' at the top if you uncomment and run checkpoint tests.
    print("\nUtils.py executed successfully.")
