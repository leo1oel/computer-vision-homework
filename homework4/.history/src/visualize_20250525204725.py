# src/visualize.py
import json  # For loading history files
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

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
        plt.savefig(save_path)
        print(f"Visualization saved to {save_path}")
        plt.close(fig)  # Close the figure to free memory if saving many
    else:
        plt.show()


def plot_training_history(history, save_dir="results/visualizations", run_id=""):
    """
    Plots training and validation loss and MIoU curves.
    Args:
        history (dict): A dictionary containing lists of 'train_loss', 'val_loss', 'val_miou'.
                        Example: {'train_loss': [...], 'val_loss': [...], 'val_miou': [...]}
        save_dir (str): Directory to save the plots.
        run_id (str): A unique identifier for the run, used in filenames.
    """
    os.makedirs(save_dir, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss"], "bo-", label="Training Loss")
    if "val_loss" in history and history["val_loss"]:
        plt.plot(epochs, history["val_loss"], "ro-", label="Validation Loss")
    plt.title(f"Training and Validation Loss ({run_id})".strip())
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    loss_plot_path = os.path.join(save_dir, f"loss_curve_{run_id}.png")
    plt.savefig(loss_plot_path)
    print(f"Loss curve saved to {loss_plot_path}")
    plt.close()

    # Plot MIoU
    if "val_miou" in history and history["val_miou"]:
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, history["val_miou"], "go-", label="Validation MIoU")
        plt.title(f"Validation MIoU ({run_id})".strip())
        plt.xlabel("Epochs")
        plt.ylabel("MIoU")
        plt.legend()
        plt.grid(True)
        miou_plot_path = os.path.join(save_dir, f"miou_curve_{run_id}.png")
        plt.savefig(miou_plot_path)
        print(f"MIoU curve saved to {miou_plot_path}")
        plt.close()
    else:
        print("No 'val_miou' found in history to plot.")


def plot_training_curves(log_dir, save_dir=None):
    """
    Plot training curves from tensorboard logs.
    Args:
        log_dir (str): Directory containing tensorboard logs
        save_dir (str, optional): Directory to save plots. If None, plots are shown.
    """
    from tensorboard.backend.event_processing import event_accumulator

    ea = event_accumulator.EventAccumulator(
        log_dir,
        size_guidance={
            event_accumulator.SCALARS: 0,
        },
    )
    ea.Reload()

    # Plot training and validation loss
    plt.figure(figsize=(10, 5))
    train_loss = ea.Scalars("Loss/train_epoch")
    val_loss = ea.Scalars("Loss/val")

    plt.plot(
        [x.step for x in train_loss], [x.value for x in train_loss], label="Train Loss"
    )
    plt.plot([x.step for x in val_loss], [x.value for x in val_loss], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    if save_dir:
        plt.savefig(os.path.join(save_dir, "loss_curves.png"))
    plt.close()

    # Plot mIoU
    plt.figure(figsize=(10, 5))
    miou = ea.Scalars("Metrics/mIoU")
    plt.plot([x.step for x in miou], [x.value for x in miou])
    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title("Validation mIoU")

    if save_dir:
        plt.savefig(os.path.join(save_dir, "miou_curve.png"))
    plt.close()

    # Plot per-class IoU
    plt.figure(figsize=(15, 8))
    class_ious = {}
    for tag in ea.Tags()["scalars"]:
        if tag.startswith("IoU/class_"):
            class_ious[tag] = ea.Scalars(tag)

    for tag, iou_data in class_ious.items():
        plt.plot(
            [x.step for x in iou_data],
            [x.value for x in iou_data],
            label=tag.split("_")[-1],
        )

    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("Per-class IoU")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    if save_dir:
        plt.savefig(os.path.join(save_dir, "per_class_iou.png"))
    plt.close()


def visualize_predictions(model, dataloader, device, num_samples=4, save_dir=None):
    """
    Visualize model predictions on validation set.
    Args:
        model (nn.Module): Trained model
        dataloader (DataLoader): Validation dataloader
        device (torch.device): Device to run inference on
        num_samples (int): Number of samples to visualize
        save_dir (str, optional): Directory to save visualizations
    """
    model.eval()

    # Get a batch of images
    images, masks = next(iter(dataloader))
    images = images[:num_samples].to(device)
    masks = masks[:num_samples]

    with torch.no_grad():
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

    # Convert to numpy for visualization
    images = images.cpu().numpy()
    masks = masks.numpy()
    preds = preds.cpu().numpy()

    # Create a grid of images
    plt.figure(figsize=(15, 5 * num_samples))

    for i in range(num_samples):
        # Original image
        plt.subplot(num_samples, 3, i * 3 + 1)
        plt.imshow(np.transpose(images[i], (1, 2, 0)))
        plt.title("Input Image")
        plt.axis("off")

        # Ground truth
        plt.subplot(num_samples, 3, i * 3 + 2)
        plt.imshow(masks[i], cmap="tab20")
        plt.title("Ground Truth")
        plt.axis("off")

        # Prediction
        plt.subplot(num_samples, 3, i * 3 + 3)
        plt.imshow(preds[i], cmap="tab20")
        plt.title("Prediction")
        plt.axis("off")

    plt.tight_layout()

    if save_dir:
        plt.savefig(os.path.join(save_dir, "predictions.png"))
    plt.close()


def log_confusion_matrix(writer, model, dataloader, device, epoch, num_classes):
    """
    Log confusion matrix to tensorboard.
    Args:
        writer (SummaryWriter): Tensorboard writer
        model (nn.Module): Trained model
        dataloader (DataLoader): Validation dataloader
        device (torch.device): Device to run inference on
        epoch (int): Current epoch
        num_classes (int): Number of classes
    """
    from sklearn.metrics import confusion_matrix

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(masks.numpy().flatten())

    # Calculate confusion matrix
    cm = confusion_matrix(all_targets, all_preds, labels=range(num_classes))

    # Log to tensorboard
    fig = plt.figure(figsize=(10, 10))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")

    writer.add_figure("Confusion Matrix", fig, epoch)
    plt.close()


def create_visualization_summary(model, dataloader, device, config, epoch, writer):
    """
    Create a comprehensive visualization summary for the current epoch.
    Args:
        model (nn.Module): Trained model
        dataloader (DataLoader): Validation dataloader
        device (torch.device): Device to run inference on
        config (dict): Configuration dictionary
        epoch (int): Current epoch
        writer (SummaryWriter): Tensorboard writer
    """
    # Visualize predictions
    visualize_predictions(model, dataloader, device, num_samples=4)

    # Log confusion matrix
    log_confusion_matrix(
        writer, model, dataloader, device, epoch, config["num_classes"]
    )

    # Log learning rate
    for param_group in model.optimizer.param_groups:
        writer.add_scalar("Learning Rate", param_group["lr"], epoch)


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

    # Example usage
    log_dir = "results/logs"
    save_dir = "results/visualizations"
    os.makedirs(save_dir, exist_ok=True)

    # Plot training curves
    plot_training_curves(log_dir, save_dir)
