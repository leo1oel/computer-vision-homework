# src/predict_refactored.py
import argparse
import os
import time

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from dataset import CityscapesDataset
from network.modeling import (
    deeplabv3_mobilenet,
    deeplabv3_resnet50,
    deeplabv3_resnet101,
    deeplabv3plus_mobilenet,
    deeplabv3plus_resnet50,
    deeplabv3plus_resnet101,
)
from utils import load_checkpoint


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
    """Get image transforms for prediction"""
    return T.Compose(
        [
            T.Resize(
                (img_height, img_width), interpolation=T.InterpolationMode.BILINEAR
            ),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def decode_segmap(temp, num_classes=19):
    """Decode segmentation map to RGB image"""
    colors = CityscapesDataset.CITYSCAPES_COLORS

    r = temp.copy()
    g = temp.copy()
    b = temp.copy()

    for l in range(0, num_classes):
        r[temp == l] = colors[l][0]
        g[temp == l] = colors[l][1]
        b[temp == l] = colors[l][2]

    rgb = np.zeros((temp.shape[0], temp.shape[1], 3))
    rgb[:, :, 0] = r / 255.0
    rgb[:, :, 1] = g / 255.0
    rgb[:, :, 2] = b / 255.0
    return rgb


def predict_single_image(model, image_path, device, transforms, num_classes):
    """Predict segmentation for a single image"""
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    original_size = image.size

    input_tensor = transforms(image).unsqueeze(0).to(device)

    # Predict
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        output = F.interpolate(
            output, size=original_size[::-1], mode="bilinear", align_corners=False
        )
        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

    return pred, np.array(image)


def visualize_prediction(image, prediction, num_classes, save_path=None):
    """Visualize prediction results"""
    # Create color map
    colored_pred = decode_segmap(prediction, num_classes)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Prediction
    axes[1].imshow(colored_pred)
    axes[1].set_title("Prediction")
    axes[1].axis("off")

    # Overlay
    overlay = 0.6 * image / 255.0 + 0.4 * colored_pred
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    # Add legend
    colors = CityscapesDataset.CITYSCAPES_COLORS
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

    patches = [
        mpatches.Patch(color=np.array(colors[i]) / 255.0, label=class_names[i])
        for i in range(min(len(colors), len(class_names)))
    ]

    plt.figlegend(
        patches,
        class_names,
        loc="center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=10,
        fontsize=8,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()

    plt.close()


def predict_batch(
    model, input_dir, output_dir, device, transforms, num_classes, visualize=True
):
    """Predict segmentation for a batch of images"""
    os.makedirs(output_dir, exist_ok=True)

    # Get all image files
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(
            [f for f in os.listdir(input_dir) if f.lower().endswith(ext)]
        )

    print(f"Found {len(image_files)} images in {input_dir}")

    for image_file in image_files:
        print(f"Processing {image_file}...")

        image_path = os.path.join(input_dir, image_file)

        # Predict
        start_time = time.time()
        pred, original_image = predict_single_image(
            model, image_path, device, transforms, num_classes
        )
        inference_time = time.time() - start_time

        # Save prediction as numpy array
        pred_path = os.path.join(
            output_dir, f"{os.path.splitext(image_file)[0]}_pred.npy"
        )
        np.save(pred_path, pred)

        # Save prediction as colored image
        colored_pred = decode_segmap(pred, num_classes)
        colored_pred_pil = Image.fromarray((colored_pred * 255).astype(np.uint8))
        colored_pred_path = os.path.join(
            output_dir, f"{os.path.splitext(image_file)[0]}_colored.png"
        )
        colored_pred_pil.save(colored_pred_path)

        # Create visualization
        if visualize:
            vis_path = os.path.join(
                output_dir, f"{os.path.splitext(image_file)[0]}_visualization.png"
            )
            visualize_prediction(original_image, pred, num_classes, vis_path)

        print(f"  Inference time: {inference_time:.3f}s")
        print(f"  Saved prediction to {pred_path}")
        print(f"  Saved colored prediction to {colored_pred_path}")


def main():
    parser = argparse.ArgumentParser(description="DeepLabV3Plus Prediction")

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

    # Input/Output arguments
    parser.add_argument(
        "--input", type=str, required=True, help="Input image path or directory"
    )
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--img_height", type=int, default=256, help="Input image height"
    )
    parser.add_argument("--img_width", type=int, default=512, help="Input image width")

    # Visualization arguments
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=True,
        help="Create visualization images",
    )
    parser.add_argument(
        "--no_visualize",
        dest="visualize",
        action="store_false",
        help="Do not create visualization images",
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

    # Create model
    print(f"Creating model: {args.model}")
    model = create_model(args.model, args.num_classes, args.output_stride)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = load_checkpoint(args.checkpoint)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(args.device)
    model.eval()

    # Create transforms
    transforms = get_transforms(args.img_height, args.img_width)

    # Predict
    if os.path.isfile(args.input):
        # Single image prediction
        print(f"Predicting single image: {args.input}")
        os.makedirs(args.output, exist_ok=True)

        pred, original_image = predict_single_image(
            model, args.input, args.device, transforms, args.num_classes
        )

        # Save results
        base_name = os.path.splitext(os.path.basename(args.input))[0]

        # Save prediction as numpy array
        pred_path = os.path.join(args.output, f"{base_name}_pred.npy")
        np.save(pred_path, pred)

        # Save prediction as colored image
        colored_pred = decode_segmap(pred, args.num_classes)
        colored_pred_pil = Image.fromarray((colored_pred * 255).astype(np.uint8))
        colored_pred_path = os.path.join(args.output, f"{base_name}_colored.png")
        colored_pred_pil.save(colored_pred_path)

        # Create visualization
        if args.visualize:
            vis_path = os.path.join(args.output, f"{base_name}_visualization.png")
            visualize_prediction(original_image, pred, args.num_classes, vis_path)

        print(f"Results saved to {args.output}")

    elif os.path.isdir(args.input):
        # Batch prediction
        print(f"Predicting batch of images from: {args.input}")
        predict_batch(
            model,
            args.input,
            args.output,
            args.device,
            transforms,
            args.num_classes,
            args.visualize,
        )
        print(f"Batch prediction completed. Results saved to {args.output}")

    else:
        raise ValueError(f"Input path {args.input} is neither a file nor a directory")


if __name__ == "__main__":
    main()
