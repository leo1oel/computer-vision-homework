# src/evaluate_refactored.py
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm

from dataset import CityscapesDataset
from network.modeling import (
    deeplabv3_mobilenet,
    deeplabv3_resnet50,
    deeplabv3_resnet101,
    deeplabv3plus_mobilenet,
    deeplabv3plus_resnet50,
    deeplabv3plus_resnet101,
)
from utils import AverageMeter, calculate_iou_per_class, calculate_miou, load_checkpoint


def create_model(model_name, num_classes, output_stride=16):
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
        num_classes=num_classes, output_stride=output_stride, pretrained_backbone=False
    )


def get_transforms(img_height, img_width):
    """Get transforms for evaluation"""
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
    """Get target transforms for evaluation"""
    return T.Compose(
        [
            T.Resize(
                (img_height, img_width), interpolation=T.InterpolationMode.NEAREST
            ),
        ]
    )


def calculate_pixel_accuracy(pred, target, ignore_index=255):
    """Calculate pixel accuracy"""
    valid_mask = target != ignore_index
    correct = (pred == target) & valid_mask
    return correct.sum().item() / valid_mask.sum().item()


def calculate_class_accuracy(pred, target, num_classes, ignore_index=255):
    """Calculate per-class accuracy"""
    class_accuracies = []

    for class_id in range(num_classes):
        class_mask = target == class_id
        if class_mask.sum() == 0:
            class_accuracies.append(float("nan"))
        else:
            correct = (pred == target) & class_mask
            accuracy = correct.sum().item() / class_mask.sum().item()
            class_accuracies.append(accuracy)

    return class_accuracies


def calculate_frequency_weighted_iou(pred, target, num_classes, ignore_index=255):
    """Calculate frequency weighted IoU"""
    valid_mask = target != ignore_index
    total_pixels = valid_mask.sum().item()

    if total_pixels == 0:
        return 0.0

    freq_weighted_iou = 0.0

    for class_id in range(num_classes):
        class_mask = target == class_id
        class_freq = class_mask.sum().item() / total_pixels

        if class_mask.sum() > 0:
            intersection = ((pred == class_id) & class_mask).sum().item()
            union = ((pred == class_id) | class_mask).sum().item()
            iou = intersection / union if union > 0 else 0.0
            freq_weighted_iou += class_freq * iou

    return freq_weighted_iou


def evaluate_model(model, dataloader, device, num_classes, ignore_index=255):
    """Evaluate model on dataset"""
    model.eval()

    # Metrics
    pixel_accuracies = AverageMeter()
    all_preds = []
    all_targets = []
    inference_times = []

    class_names = [
        "road",
        "sidewalk",
        "building",
        "wall",
        "fence",
        "pole",
        "traffic light",
        "traffic sign",
        "vegetation",
        "terrain",
        "sky",
        "person",
        "rider",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
    ]

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            # Measure inference time
            start_time = time.time()
            outputs = model(images)
            inference_time = time.time() - start_time
            inference_times.append(inference_time)

            # Get predictions
            preds = torch.argmax(outputs, dim=1)

            # Calculate pixel accuracy for this batch
            for pred, target in zip(preds, masks):
                pred_np = pred.cpu().numpy()
                target_np = target.cpu().numpy()

                pixel_acc = calculate_pixel_accuracy(pred_np, target_np, ignore_index)
                pixel_accuracies.update(pixel_acc)

                all_preds.append(pred_np)
                all_targets.append(target_np)

    # Concatenate all predictions and targets
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Calculate metrics
    iou_per_class = calculate_iou_per_class(
        all_preds, all_targets, num_classes, ignore_index
    )
    miou = calculate_miou(iou_per_class)

    # Calculate class accuracies
    class_accuracies = []
    for class_id in range(num_classes):
        class_mask = all_targets == class_id
        if class_mask.sum() == 0:
            class_accuracies.append(float("nan"))
        else:
            correct = (all_preds == all_targets) & class_mask
            accuracy = correct.sum() / class_mask.sum()
            class_accuracies.append(accuracy)

    # Calculate frequency weighted IoU
    freq_weighted_iou = calculate_frequency_weighted_iou(
        all_preds, all_targets, num_classes, ignore_index
    )

    # Calculate mean class accuracy (excluding NaN values)
    valid_class_accuracies = [acc for acc in class_accuracies if not np.isnan(acc)]
    mean_class_accuracy = (
        np.mean(valid_class_accuracies) if valid_class_accuracies else 0.0
    )

    # Inference statistics
    mean_inference_time = np.mean(inference_times)
    fps = 1.0 / mean_inference_time

    results = {
        "pixel_accuracy": pixel_accuracies.avg,
        "mean_class_accuracy": mean_class_accuracy,
        "miou": miou,
        "frequency_weighted_iou": freq_weighted_iou,
        "iou_per_class": iou_per_class.tolist(),
        "class_accuracies": class_accuracies,
        "mean_inference_time": mean_inference_time,
        "fps": fps,
        "class_names": class_names[:num_classes],
    }

    return results


def print_results(results):
    """Print evaluation results"""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print(f"Pixel Accuracy: {results['pixel_accuracy']:.4f}")
    print(f"Mean Class Accuracy: {results['mean_class_accuracy']:.4f}")
    print(f"Mean IoU: {results['miou']:.4f}")
    print(f"Frequency Weighted IoU: {results['frequency_weighted_iou']:.4f}")
    print(f"Mean Inference Time: {results['mean_inference_time']:.4f}s")
    print(f"FPS: {results['fps']:.2f}")

    print("\nPer-Class Results:")
    print("-" * 60)
    print(f"{'Class':<15} {'IoU':<8} {'Accuracy':<10}")
    print("-" * 60)

    for i, class_name in enumerate(results["class_names"]):
        iou = results["iou_per_class"][i]
        acc = results["class_accuracies"][i]

        iou_str = f"{iou:.4f}" if not np.isnan(iou) else "N/A"
        acc_str = f"{acc:.4f}" if not np.isnan(acc) else "N/A"

        print(f"{class_name:<15} {iou_str:<8} {acc_str:<10}")

    print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="DeepLabV3Plus Evaluation")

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
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument("--num_classes", type=int, default=19, help="Number of classes")
    parser.add_argument(
        "--output_stride", type=int, default=16, choices=[8, 16], help="Output stride"
    )

    # Data arguments
    parser.add_argument(
        "--data_root", type=str, required=True, help="Path to dataset root"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate",
    )
    parser.add_argument(
        "--ignore_index", type=int, default=255, help="Ignore index for evaluation"
    )
    parser.add_argument(
        "--img_height", type=int, default=256, help="Input image height"
    )
    parser.add_argument("--img_width", type=int, default=512, help="Input image width")
    parser.add_argument(
        "--batch_size", type=int, default=4, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--num_workers", type=int, default=2, help="Number of data loading workers"
    )

    # Output arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/evaluation",
        help="Directory to save evaluation results",
    )
    parser.add_argument(
        "--save_results",
        action="store_true",
        help="Save evaluation results to JSON file",
    )

    # System arguments
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )

    args = parser.parse_args()

    print(f"Arguments: {vars(args)}")

    # Create output directory
    if args.save_results:
        os.makedirs(args.output_dir, exist_ok=True)

    # Create model
    print(f"Creating model: {args.model}")
    model = create_model(args.model, args.num_classes, args.output_stride)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = load_checkpoint(args.checkpoint)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(args.device)

    # Create dataset and dataloader
    print(f"Loading dataset: {args.data_root}")
    image_transforms = get_transforms(args.img_height, args.img_width)
    target_transforms = get_target_transforms(args.img_height, args.img_width)

    dataset = CityscapesDataset(
        data_root=args.data_root,
        split=args.split,
        image_transforms=image_transforms,
        target_transforms=target_transforms,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"Dataset size: {len(dataset)}")

    # Evaluate model
    print("Starting evaluation...")
    results = evaluate_model(
        model, dataloader, args.device, args.num_classes, args.ignore_index
    )

    # Print results
    print_results(results)

    # Save results
    if args.save_results:
        # Add metadata to results
        results["metadata"] = {
            "model": args.model,
            "checkpoint": args.checkpoint,
            "dataset_split": args.split,
            "dataset_size": len(dataset),
            "num_classes": args.num_classes,
            "output_stride": args.output_stride,
            "img_height": args.img_height,
            "img_width": args.img_width,
            "batch_size": args.batch_size,
        }

        # Save to JSON
        results_file = os.path.join(
            args.output_dir, f"evaluation_results_{args.split}.json"
        )
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
