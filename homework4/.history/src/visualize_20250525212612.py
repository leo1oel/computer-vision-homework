# src/visualize.py
import glob
import json  # For loading history files
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

# Set style for better plots
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

# Attempt to import CITYSCAPES_COLORS and IGNORE_LABEL from dataset.py
# This is important for consistent color mapping.
try:
    from dataset import CityscapesDataset

    # Ensure these are class attributes or directly accessible
    CITYSCAPES_COLORS_LIST = CityscapesDataset.CITYSCAPES_COLORS
    CITYSCAPES_IGNORE_LABEL = CityscapesDataset.CITYSCAPES_IGNORE_LABEL
    NUM_CLASSES = CityscapesDataset.NUM_CLASSES  # 19 classes + 1 void usually
except ImportError:
    print(
        "Warning: Could not import from dataset.py. Using fallback color map and ignore_label."
    )
    # Fallback definitions if dataset.py is not found or structured differently
    CITYSCAPES_COLORS_LIST = [
        (128, 64, 128),
        (244, 35, 232),
        (70, 70, 70),
        (102, 102, 156),
        (190, 153, 153),
        (153, 153, 153),
        (250, 170, 30),
        (220, 220, 0),
        (107, 142, 35),
        (152, 251, 152),
        (70, 130, 180),
        (220, 20, 60),
        (255, 0, 0),
        (0, 0, 142),
        (0, 0, 70),
        (0, 60, 100),
        (0, 80, 100),
        (0, 0, 230),
        (119, 11, 32),
        (
            0,
            0,
            0,
        ),  # Typically for void/ignore, or if num_classes is 20 for 19+background
    ]
    CITYSCAPES_IGNORE_LABEL = 255
    NUM_CLASSES = 20  # Defaulting to 20 (19 classes + 1 background/void)

# Create a color map array from the list
# Ensure the color map has enough colors for NUM_CLASSES or handles ignore_label
color_map_array = np.array(CITYSCAPES_COLORS_LIST, dtype=np.uint8)
if len(color_map_array) < NUM_CLASSES:
    print(
        f"Warning: CITYSCAPES_COLORS_LIST has {len(color_map_array)} colors, but NUM_CLASSES is {NUM_CLASSES}."
    )
    # Pad with black or repeat colors if necessary, or raise an error
    padding_colors = np.array(
        [[0, 0, 0]] * (NUM_CLASSES - len(color_map_array)), dtype=np.uint8
    )
    if padding_colors.shape[0] > 0:  # only concatenate if there's something to pad
        color_map_array = np.concatenate([color_map_array, padding_colors], axis=0)


def mask_to_rgb(
    mask_tensor, num_classes=NUM_CLASSES, ignore_index=CITYSCAPES_IGNORE_LABEL
):
    """
    Converts a segmentation mask (tensor of class IDs) to an RGB image.
    Args:
        mask_tensor (torch.Tensor or np.ndarray): Segmentation mask of shape (H, W) with class IDs.
        num_classes (int): Number of classes.
        ignore_index (int): Label to be mapped to black or a specific color.
    Returns:
        np.ndarray: RGB image of shape (H, W, 3).
    """
    if isinstance(mask_tensor, torch.Tensor):
        mask_np = mask_tensor.cpu().numpy()
    else:
        mask_np = mask_tensor

    h, w = mask_np.shape
    rgb_image = np.zeros((h, w, 3), dtype=np.uint8)

    # Use the global color_map_array
    # Ensure color_map_array is correctly sized for num_classes.
    # The ignore_index should ideally map to a specific color (e.g., black)
    # or be handled such that it doesn't cause an out-of-bounds error.

    for cls_id in range(num_classes):  # Iterate up to num_classes
        if cls_id >= len(color_map_array):  # Safety break if color_map is too small
            print(
                f"Warning: Class ID {cls_id} is out of bounds for color_map_array (size {len(color_map_array)}). Using black."
            )
            color = np.array([0, 0, 0], dtype=np.uint8)
        else:
            color = color_map_array[cls_id]
        rgb_image[mask_np == cls_id] = color

    # Handle ignore_index specifically: map it to black
    if ignore_index is not None:
        rgb_image[mask_np == ignore_index] = [0, 0, 0]  # Black for ignore_index

    return rgb_image


def denormalize_image(
    tensor_image, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
):
    """
    Denormalizes a tensor image.
    Args:
        tensor_image (torch.Tensor): Normalized image tensor of shape (3, H, W).
        mean (tuple): Mean used for normalization.
        std (tuple): Standard deviation used for normalization.
    Returns:
        np.ndarray: Denormalized image as a NumPy array (H, W, 3) in range [0, 255].
    """
    if isinstance(tensor_image, torch.Tensor):
        img_np = (
            tensor_image.cpu().clone().numpy()
        )  # Clone to avoid modifying original tensor
    else:  # Assuming it's already a numpy array in C,H,W format
        img_np = np.array(tensor_image)

    # Transpose from (C, H, W) to (H, W, C)
    img_np = np.transpose(img_np, (1, 2, 0))

    # Denormalize
    mean_np = np.array(mean)
    std_np = np.array(std)
    img_np = img_np * std_np + mean_np  # Broadcasting std and mean

    # Clip values to [0, 1] and scale to [0, 255]
    img_np = np.clip(img_np, 0, 1) * 255
    return img_np.astype(np.uint8)


def visualize_segmentation(
    image_tensor,
    true_mask_tensor,
    pred_mask_tensor,
    num_classes=NUM_CLASSES,
    ignore_index=CITYSCAPES_IGNORE_LABEL,
    figsize=(15, 5),
    save_path=None,
    title_suffix="",
):
    """
    Visualizes the original image, ground truth mask, and predicted mask.
    Args:
        image_tensor (torch.Tensor): Original image tensor (normalized, shape (3, H, W)).
        true_mask_tensor (torch.Tensor): Ground truth mask tensor (class IDs, shape (H, W)).
        pred_mask_tensor (torch.Tensor): Predicted mask tensor (class IDs, shape (H, W)).
        num_classes (int): Number of classes for color mapping.
        ignore_index (int): Ignore index for color mapping.
        figsize (tuple): Figure size for matplotlib.
        save_path (str, optional): Path to save the figure. If None, shows the plot.
        title_suffix (str, optional): Suffix to add to the plot title.
    """
    denorm_image = denormalize_image(image_tensor)
    true_mask_rgb = mask_to_rgb(true_mask_tensor, num_classes, ignore_index)
    pred_mask_rgb = mask_to_rgb(pred_mask_tensor, num_classes, ignore_index)

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.suptitle(f"Segmentation Result {title_suffix}".strip(), fontsize=16)

    axes[0].imshow(denorm_image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(true_mask_rgb)
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")

    axes[2].imshow(pred_mask_rgb)
    axes[2].set_title("Predicted Mask")
    axes[2].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout to make space for suptitle

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Visualization saved to {save_path}")
        plt.close(fig)  # Close the figure to free memory if saving many
    else:
        plt.show()


def plot_training_history(
    history, save_dir="results/visualizations", run_id="", fold_id=None
):
    """
    Plots training and validation loss and MIoU curves.
    Args:
        history (dict): A dictionary containing lists of 'train_loss', 'val_loss', 'val_miou'.
                        Example: {'train_loss': [...], 'val_loss': [...], 'val_miou': [...]}
        save_dir (str): Directory to save the plots.
        run_id (str): A unique identifier for the run, used in filenames.
        fold_id (int, optional): Fold identifier for cross-validation.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        f"Training History {f'- Fold {fold_id}' if fold_id is not None else ''} - {run_id}",
        fontsize=16,
    )

    epochs = range(1, len(history["train_loss"]) + 1)

    # Plot training and validation loss
    axes[0, 0].plot(
        epochs, history["train_loss"], "b-", label="Training Loss", linewidth=2
    )
    axes[0, 0].plot(
        epochs, history["val_loss"], "r-", label="Validation Loss", linewidth=2
    )
    axes[0, 0].set_title("Training and Validation Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot validation MIoU
    axes[0, 1].plot(
        epochs, history["val_miou"], "g-", label="Validation MIoU", linewidth=2
    )
    axes[0, 1].set_title("Validation Mean IoU")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MIoU")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot learning rate if available
    if "learning_rates" in history and history["learning_rates"]:
        axes[1, 0].plot(epochs, history["learning_rates"], "purple", linewidth=2)
        axes[1, 0].set_title("Learning Rate Schedule")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Learning Rate")
        axes[1, 0].set_yscale("log")
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(
            0.5,
            0.5,
            "Learning Rate\nNot Available",
            ha="center",
            va="center",
            transform=axes[1, 0].transAxes,
        )
        axes[1, 0].set_title("Learning Rate Schedule")

    # Plot IoU per class for the last epoch if available
    if "iou_per_class" in history and history["iou_per_class"]:
        last_iou = history["iou_per_class"][-1]
        if isinstance(last_iou, list) and len(last_iou) > 0:
            class_names = [f"Class {i}" for i in range(len(last_iou))]
            bars = axes[1, 1].bar(class_names, last_iou, alpha=0.7)
            axes[1, 1].set_title("IoU per Class (Final Epoch)")
            axes[1, 1].set_xlabel("Class")
            axes[1, 1].set_ylabel("IoU")
            axes[1, 1].tick_params(axis="x", rotation=45)

            # Color bars based on IoU value
            for bar, iou in zip(bars, last_iou):
                if iou > 0.7:
                    bar.set_color("green")
                elif iou > 0.5:
                    bar.set_color("orange")
                else:
                    bar.set_color("red")
        else:
            axes[1, 1].text(
                0.5,
                0.5,
                "IoU per Class\nNot Available",
                ha="center",
                va="center",
                transform=axes[1, 1].transAxes,
            )
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "IoU per Class\nNot Available",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
        )
        axes[1, 1].set_title("IoU per Class (Final Epoch)")

    plt.tight_layout()

    # Save the plot
    fold_suffix = f"_fold_{fold_id}" if fold_id is not None else ""
    save_path = os.path.join(save_dir, f"training_history{fold_suffix}_{run_id}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Training history plot saved to {save_path}")
    plt.close(fig)


def plot_cross_validation_summary(
    histories, save_dir="results/visualizations", run_id=""
):
    """
    Plot summary of cross-validation results across all folds.
    Args:
        histories (list): List of history dictionaries from each fold.
        save_dir (str): Directory to save the plots.
        run_id (str): A unique identifier for the run.
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"Cross-Validation Summary - {run_id}", fontsize=16)

    # Collect data from all folds
    all_train_losses = []
    all_val_losses = []
    all_val_mious = []
    final_mious = []

    for i, history in enumerate(histories):
        if history:  # Check if history is not empty
            epochs = range(1, len(history["train_loss"]) + 1)

            # Plot individual fold curves
            axes[0, 0].plot(
                epochs, history["train_loss"], alpha=0.3, label=f"Fold {i + 1}"
            )
            axes[0, 1].plot(
                epochs, history["val_loss"], alpha=0.3, label=f"Fold {i + 1}"
            )
            axes[1, 0].plot(
                epochs, history["val_miou"], alpha=0.3, label=f"Fold {i + 1}"
            )

            all_train_losses.append(history["train_loss"])
            all_val_losses.append(history["val_loss"])
            all_val_mious.append(history["val_miou"])
            final_mious.append(max(history["val_miou"]) if history["val_miou"] else 0)

    # Calculate and plot mean curves
    if all_train_losses:
        min_length = min(len(losses) for losses in all_train_losses)
        mean_train_loss = np.mean(
            [losses[:min_length] for losses in all_train_losses], axis=0
        )
        mean_val_loss = np.mean(
            [losses[:min_length] for losses in all_val_losses], axis=0
        )
        mean_val_miou = np.mean([mious[:min_length] for mious in all_val_mious], axis=0)

        epochs = range(1, min_length + 1)
        axes[0, 0].plot(epochs, mean_train_loss, "b-", linewidth=3, label="Mean")
        axes[0, 1].plot(epochs, mean_val_loss, "r-", linewidth=3, label="Mean")
        axes[1, 0].plot(epochs, mean_val_miou, "g-", linewidth=3, label="Mean")

    axes[0, 0].set_title("Training Loss Across Folds")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title("Validation Loss Across Folds")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title("Validation MIoU Across Folds")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("MIoU")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot final MIoU distribution
    if final_mious:
        axes[1, 1].bar(range(1, len(final_mious) + 1), final_mious, alpha=0.7)
        axes[1, 1].axhline(
            y=np.mean(final_mious),
            color="r",
            linestyle="--",
            label=f"Mean: {np.mean(final_mious):.4f}",
        )
        axes[1, 1].set_title("Final MIoU per Fold")
        axes[1, 1].set_xlabel("Fold")
        axes[1, 1].set_ylabel("Best MIoU")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = os.path.join(save_dir, f"cross_validation_summary_{run_id}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Cross-validation summary saved to {save_path}")
    plt.close(fig)


def plot_ablation_study(
    ablation_results, save_dir="results/visualizations", study_name="ablation_study"
):
    """
    Plot ablation study results comparing different configurations.
    Args:
        ablation_results (dict): Dictionary with configuration names as keys and results as values.
                                Format: {config_name: {'final_miou': float, 'history': dict}}
        save_dir (str): Directory to save the plots.
        study_name (str): Name of the ablation study.
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"Ablation Study: {study_name}", fontsize=16)

    # Extract data
    config_names = list(ablation_results.keys())
    final_mious = [ablation_results[name]["final_miou"] for name in config_names]

    # Plot 1: Final MIoU comparison
    bars = axes[0, 0].bar(config_names, final_mious, alpha=0.7)
    axes[0, 0].set_title("Final MIoU Comparison")
    axes[0, 0].set_ylabel("MIoU")
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].grid(True, alpha=0.3)

    # Color bars based on performance
    max_miou = max(final_mious)
    for bar, miou in zip(bars, final_mious):
        if miou == max_miou:
            bar.set_color("gold")
        elif miou > max_miou * 0.95:
            bar.set_color("green")
        elif miou > max_miou * 0.9:
            bar.set_color("orange")
        else:
            bar.set_color("red")

    # Plot 2: Training curves comparison
    for name in config_names:
        if "history" in ablation_results[name] and ablation_results[name]["history"]:
            history = ablation_results[name]["history"]
            if "val_miou" in history:
                epochs = range(1, len(history["val_miou"]) + 1)
                axes[0, 1].plot(epochs, history["val_miou"], label=name, linewidth=2)

    axes[0, 1].set_title("Validation MIoU Curves")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MIoU")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Loss curves comparison
    for name in config_names:
        if "history" in ablation_results[name] and ablation_results[name]["history"]:
            history = ablation_results[name]["history"]
            if "val_loss" in history:
                epochs = range(1, len(history["val_loss"]) + 1)
                axes[1, 0].plot(epochs, history["val_loss"], label=name, linewidth=2)

    axes[1, 0].set_title("Validation Loss Curves")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Performance improvement table
    axes[1, 1].axis("tight")
    axes[1, 1].axis("off")

    # Create table data
    table_data = []
    baseline_miou = min(final_mious)  # Use minimum as baseline
    for name, miou in zip(config_names, final_mious):
        improvement = (
            ((miou - baseline_miou) / baseline_miou * 100) if baseline_miou > 0 else 0
        )
        table_data.append([name, f"{miou:.4f}", f"{improvement:+.2f}%"])

    table = axes[1, 1].table(
        cellText=table_data,
        colLabels=["Configuration", "Final MIoU", "Improvement"],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    axes[1, 1].set_title("Performance Summary")

    plt.tight_layout()

    save_path = os.path.join(save_dir, f"{study_name}_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Ablation study plot saved to {save_path}")
    plt.close(fig)


def load_training_history(history_path):
    """
    Load training history from JSON file.
    Args:
        history_path (str): Path to the history JSON file.
    Returns:
        dict: Training history dictionary.
    """
    try:
        with open(history_path, "r") as f:
            history = json.load(f)
        return history
    except Exception as e:
        print(f"Error loading history from {history_path}: {e}")
        return None


def create_ablation_study_from_logs(log_dir, save_dir="results/visualizations"):
    """
    Create ablation study plots from existing log files.
    Args:
        log_dir (str): Directory containing training history JSON files.
        save_dir (str): Directory to save the plots.
    """
    # Find all history files
    history_files = glob.glob(os.path.join(log_dir, "*_history.json"))

    if not history_files:
        print(f"No history files found in {log_dir}")
        return

    ablation_results = {}

    for history_file in history_files:
        # Extract configuration name from filename
        filename = os.path.basename(history_file)
        config_name = filename.replace("_history.json", "").replace("fold_", "")

        history = load_training_history(history_file)
        if history and "val_miou" in history and history["val_miou"]:
            final_miou = max(history["val_miou"])
            ablation_results[config_name] = {
                "final_miou": final_miou,
                "history": history,
            }

    if ablation_results:
        plot_ablation_study(ablation_results, save_dir, "training_comparison")
        print(f"Created ablation study from {len(ablation_results)} configurations")
    else:
        print("No valid training histories found for ablation study")


if __name__ == "__main__":
    print("--- Testing Visualization Utilities ---")

    # --- Configuration for example ---
    IMG_HEIGHT = 128  # Smaller for quicker test
    IMG_WIDTH = 256
    N_CHANNELS = 3
    # Use NUM_CLASSES from the top, which should be 20 (or your dataset's actual number)
    # For this test, let's assume 4 classes for simplicity in creating dummy masks
    test_num_classes = 4
    test_ignore_index = 255

    # Override global color_map_array for this specific test if needed, or ensure it's large enough
    # For this test, we'll use a subset of colors for test_num_classes
    test_color_map = np.array(
        [
            [128, 64, 128],  # Road
            [70, 70, 70],  # Building
            [107, 142, 35],  # Vegetation
            [0, 0, 142],  # Car
        ],
        dtype=np.uint8,
    )

    # --- Create dummy data ---
    # Dummy image (normalized)
    dummy_image_tensor = (
        torch.rand(N_CHANNELS, IMG_HEIGHT, IMG_WIDTH) * 0.5 + 0.25
    )  # Random in a smaller range

    # Dummy ground truth mask (class IDs)
    dummy_true_mask = torch.randint(
        0, test_num_classes, (IMG_HEIGHT, IMG_WIDTH), dtype=torch.long
    )
    dummy_true_mask[IMG_HEIGHT // 2 :, :] = test_ignore_index  # Add some ignore regions

    # Dummy predicted mask (class IDs)
    dummy_pred_mask = torch.randint(
        0, test_num_classes, (IMG_HEIGHT, IMG_WIDTH), dtype=torch.long
    )
    # Make prediction slightly different from truth
    dummy_pred_mask[dummy_true_mask == 0] = 1  # Where true is class 0, predict class 1
    dummy_pred_mask[
        IMG_HEIGHT // 4 : IMG_HEIGHT // 2, IMG_WIDTH // 4 : IMG_WIDTH // 2
    ] = 2  # Add a patch of class 2

    # --- Test mask_to_rgb ---
    # Temporarily use test_color_map for this specific test case
    original_color_map = color_map_array
    color_map_array = test_color_map  # Override global for this test

    print("\nTesting mask_to_rgb...")
    true_mask_rgb_test = mask_to_rgb(
        dummy_true_mask, num_classes=test_num_classes, ignore_index=test_ignore_index
    )
    pred_mask_rgb_test = mask_to_rgb(
        dummy_pred_mask, num_classes=test_num_classes, ignore_index=test_ignore_index
    )
    assert true_mask_rgb_test.shape == (IMG_HEIGHT, IMG_WIDTH, 3)
    assert pred_mask_rgb_test.shape == (IMG_HEIGHT, IMG_WIDTH, 3)
    print("mask_to_rgb test successful (shapes are correct).")
    # Check if ignore index is black
    assert np.all(true_mask_rgb_test[dummy_true_mask == test_ignore_index] == [0, 0, 0])
    print("Ignore index correctly mapped to black.")

    color_map_array = original_color_map  # Restore global

    # --- Test visualize_segmentation ---
    print(
        "\nTesting visualize_segmentation (will show a plot or save if path provided)..."
    )
    # For CI/testing without display, provide a save_path
    test_save_dir = "results/test_visualizations"
    os.makedirs(test_save_dir, exist_ok=True)
    test_save_path = os.path.join(test_save_dir, "test_segmentation_output.png")

    # Use the globally defined NUM_CLASSES and CITYSCAPES_IGNORE_LABEL for visualize_segmentation
    # as it's intended for the actual dataset.
    # However, our dummy masks were created with test_num_classes.
    # For a consistent test, we should either:
    # 1. Create dummy masks with NUM_CLASSES, or
    # 2. Pass test_num_classes to visualize_segmentation for this specific test.
    # Let's do option 2 for this isolated test.
    visualize_segmentation(
        dummy_image_tensor,
        dummy_true_mask,
        dummy_pred_mask,
        num_classes=test_num_classes,  # Using test_num_classes for this dummy data
        ignore_index=test_ignore_index,
        save_path=test_save_path,
        title_suffix="(Test)",
    )
    if os.path.exists(test_save_path):
        print(f"visualize_segmentation test plot saved to {test_save_path}")
    else:
        print(
            "visualize_segmentation test plot was displayed (if not run in headless environment)."
        )

    # --- Test plot_training_history ---
    print("\nTesting plot_training_history...")
    dummy_history = {
        "train_loss": np.random.rand(20) * 2 + 0.5,  # Losses decrease
        "val_loss": np.random.rand(20) * 1.5 + 0.3,
        "val_miou": np.sort(np.random.rand(20) * 0.6 + 0.1),  # MIoU increases
    }
    # Create dummy history file to test loading (optional)
    dummy_history_path = os.path.join(test_save_dir, "dummy_history.json")
    with open(dummy_history_path, "w") as f:
        # Convert numpy arrays to lists for JSON serialization
        json_history = {k: list(v) for k, v in dummy_history.items()}
        json.dump(json_history, f)

    # Test plotting from dictionary
    plot_training_history(dummy_history, save_dir=test_save_dir, run_id="test_run_dict")

    # Test plotting by loading from a JSON file (example of how you might use it)
    if os.path.exists(dummy_history_path):
        with open(dummy_history_path, "r") as f:
            loaded_history = json.load(f)
        plot_training_history(
            loaded_history, save_dir=test_save_dir, run_id="test_run_json"
        )

    print("\nVisualization utilities testing finished.")
    print(f"Check the '{test_save_dir}' directory for output plots.")
