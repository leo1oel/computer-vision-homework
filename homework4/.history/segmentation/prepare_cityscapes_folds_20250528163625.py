import argparse
import glob
import os
import random

from sklearn.model_selection import KFold


def prepare_folds(cityscapes_path, output_dir, n_splits=3):
    """
    Prepares 3-fold cross-validation splits for the Cityscapes dataset.

    Args:
        cityscapes_path (str): Path to the root Cityscapes directory
                                (containing leftImg8bit and gtFine).
        output_dir (str): Directory to save the split files.
        n_splits (int): Number of folds for cross-validation.
    """
    leftimg8bit_path = os.path.join(cityscapes_path, "leftImg8bit")
    train_img_dir = os.path.join(leftimg8bit_path, "train")
    val_img_dir = os.path.join(leftimg8bit_path, "val")

    train_files = []
    for city_folder in os.listdir(train_img_dir):
        city_path = os.path.join(train_img_dir, city_folder)
        if os.path.isdir(city_path):
            train_files.extend(glob.glob(os.path.join(city_path, "*.png")))

    val_files = []
    for city_folder in os.listdir(val_img_dir):
        city_path = os.path.join(val_img_dir, city_folder)
        if os.path.isdir(city_path):
            val_files.extend(glob.glob(os.path.join(city_path, "*.png")))

    all_files = train_files + val_files
    # Get relative paths from the leftImg8bit directory
    all_files_relative = sorted(
        [os.path.relpath(f, leftimg8bit_path) for f in all_files]
    )

    # Ensure consistent shuffling for reproducibility if needed
    random.seed(42)
    random.shuffle(all_files_relative)

    kf = KFold(n_splits=n_splits, shuffle=False)  # Shuffle is already done

    os.makedirs(output_dir, exist_ok=True)

    for i, (train_index, val_index) in enumerate(kf.split(all_files_relative)):
        fold_train_files = [all_files_relative[k] for k in train_index]
        fold_val_files = [all_files_relative[k] for k in val_index]

        with open(os.path.join(output_dir, f"fold_{i + 1}_train_split.txt"), "w") as f:
            for item in fold_train_files:
                f.write(f"{item}\\n")

        with open(os.path.join(output_dir, f"fold_{i + 1}_val_split.txt"), "w") as f:
            for item in fold_val_files:
                f.write(f"{item}\\n")

        print(f"Fold {i + 1}: {len(fold_train_files)} train, {len(fold_val_files)} val")

    print(f"Split files saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Cityscapes k-fold splits.")
    parser.add_argument(
        "cityscapes_path",
        type=str,
        help="Absolute path to the Cityscapes dataset directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="segmentation/configs/cityscapes/splits",
        help="Directory to save the split files.",
    )
    parser.add_argument("--n_splits", type=int, default=3, help="Number of folds.")

    args = parser.parse_args()
    prepare_folds(args.cityscapes_path, args.output_dir, args.n_splits)
    print(
        f"Please run this script from your workspace root: python {os.path.join(args.output_dir, '../..', 'prepare_cityscapes_folds.py')} /path/to/your/cityscapes"
    )
    print(
        "Replace '/path/to/your/cityscapes' with the actual path to your Cityscapes dataset."
    )
