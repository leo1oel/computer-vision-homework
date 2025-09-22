# src/dataset.py
import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class CityscapesDataset(Dataset):
    """
    Cityscapes Dataset Class for semantic segmentation, aligned with official 19 evaluation classes.
    """

    # Standard Cityscapes colors for the 19 evaluation classes (trainId 0-18)
    CITYSCAPES_COLORS = [
        (128, 64, 128),  # road
        (244, 35, 232),  # sidewalk
        (70, 70, 70),  # building
        (102, 102, 156),  # wall
        (190, 153, 153),  # fence
        (153, 153, 153),  # pole
        (250, 170, 30),  # traffic light
        (220, 220, 0),  # traffic sign
        (107, 142, 35),  # vegetation
        (152, 251, 152),  # terrain
        (70, 130, 180),  # sky
        (220, 20, 60),  # person
        (255, 0, 0),  # rider
        (0, 0, 142),  # car
        (0, 0, 70),  # truck
        (0, 60, 100),  # bus
        (0, 80, 100),  # train
        (0, 0, 230),  # motorcycle
        (119, 11, 32),  # bicycle
    ]
    CITYSCAPES_IGNORE_LABEL = 255  # Standard ignore label

    # Official Cityscapes mapping from original label IDs to train IDs (0-18 for 19 classes, 255 for ignore)
    LABEL_MAPPING = {
        # Train IDs (0-18) for the 19 evaluation classes
        7: 0,  # road
        8: 1,  # sidewalk
        11: 2,  # building
        12: 3,  # wall
        13: 4,  # fence
        17: 5,  # pole
        19: 6,  # traffic light
        20: 7,  # traffic sign
        21: 8,  # vegetation
        22: 9,  # terrain
        23: 10,  # sky
        24: 11,  # person
        25: 12,  # rider
        26: 13,  # car
        27: 14,  # truck
        28: 15,  # bus
        31: 16,  # train
        32: 17,  # motorcycle
        33: 18,  # bicycle
        # Other IDs are mapped to ignore_label (255)
        0: 255,  # unlabeled
        1: 255,  # ego vehicle
        2: 255,  # rectification border
        3: 255,  # out of roi
        4: 255,  # static
        5: 255,  # dynamic
        6: 255,  # ground
        9: 255,  # parking
        10: 255,  # rail track
        14: 255,  # guard rail
        15: 255,  # bridge
        16: 255,  # tunnel
        18: 255,  # polegroup
        29: 255,  # caravan
        30: 255,  # trailer
        -1: 255,  # license plate (often represented as -1 or 255 in source files)
    }
    # Number of classes for segmentation (19 evaluation classes, trainIds 0-18)
    # The ignore_index (255) is handled separately by the loss function.
    NUM_CLASSES = 19

    def __init__(
        self,
        data_root,
        split="train",
        image_transforms=None,
        target_transforms=None,
        common_transforms=None,
    ):
        self.data_root = data_root
        self.split = split
        self.image_transforms = image_transforms
        self.target_transforms = target_transforms
        self.common_transforms = common_transforms

        self.images_dir = os.path.join(data_root, "leftImg8bit", split)
        self.masks_dir = os.path.join(
            data_root, "gtFine", split
        )  # gtFine contains labelId PNGs

        self.image_files = []
        self.mask_files = []

        # Check for existence of image directory
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

        # Populate image_files
        for city_folder in sorted(os.listdir(self.images_dir)):  # Sort for consistency
            city_folder_path = os.path.join(self.images_dir, city_folder)
            if os.path.isdir(city_folder_path):
                search_pattern_img = os.path.join(city_folder_path, "*_leftImg8bit.png")
                self.image_files.extend(sorted(glob.glob(search_pattern_img)))

        # For train/val, gtFine masks are expected. For test, they might not exist or be relevant for local eval.
        if self.split != "test":
            if not os.path.exists(self.masks_dir):
                raise FileNotFoundError(
                    f"Masks directory {self.masks_dir} required for split '{self.split}' but not found."
                )

            # Create a set of mask basenames for quick lookup and filtering
            # This ensures we only use images that have a corresponding mask.
            existing_mask_basenames = set()
            for city_folder in sorted(os.listdir(self.masks_dir)):
                city_mask_folder_path = os.path.join(self.masks_dir, city_folder)
                if os.path.isdir(city_mask_folder_path):
                    # We are looking for '*_gtFine_labelIds.png'
                    for mask_file_path in glob.glob(
                        os.path.join(city_mask_folder_path, "*_gtFine_labelIds.png")
                    ):
                        existing_mask_basenames.add(os.path.basename(mask_file_path))

            valid_image_files = []
            corresponding_mask_files = []
            for img_path in self.image_files:
                base_name = os.path.basename(img_path)
                # Construct the expected mask filename from the image filename
                mask_basename = base_name.replace(
                    "_leftImg8bit.png", "_gtFine_labelIds.png"
                )

                if mask_basename in existing_mask_basenames:
                    city = os.path.basename(
                        os.path.dirname(img_path)
                    )  # Get city from image path
                    mask_path = os.path.join(
                        self.masks_dir, city, mask_basename
                    )  # Construct full mask path
                    valid_image_files.append(img_path)
                    corresponding_mask_files.append(mask_path)
                # else:
                #     print(f"Debug: Mask {mask_basename} not found for image {base_name}. Skipping.")

            self.image_files = valid_image_files
            self.mask_files = corresponding_mask_files

            if len(self.image_files) == 0:
                print(
                    f"Warning: No image-mask pairs found for split '{self.split}' after filtering."
                )
            elif len(self.image_files) != len(
                self.mask_files
            ):  # Should not happen with current logic
                print(
                    f"Error: Mismatch after filtering. Images: {len(self.image_files)}, Masks: {len(self.mask_files)}"
                )

        elif (
            self.split == "test"
        ):  # For test set, we don't require masks for local processing usually
            self.mask_files = [None] * len(
                self.image_files
            )  # Fill with None placeholders

        print(f"Found {len(self.image_files)} images for split '{self.split}'.")
        if self.split != "test":
            print(
                f"Found {len(self.mask_files)} corresponding masks for split '{self.split}'."
            )

    def __len__(self):
        return len(self.image_files)

    def _map_labels(self, mask_pil):
        """Maps Cityscapes original label IDs to train IDs (0-18, 255 for ignore)."""
        mask_np = np.array(mask_pil, dtype=np.uint8)
        # Initialize with ignore_label. Pixels whose IDs are not in LABEL_MAPPING.keys()
        # will remain ignore_label. This is the correct behavior.
        mapped_mask = np.full_like(
            mask_np, self.CITYSCAPES_IGNORE_LABEL, dtype=np.uint8
        )
        for original_id, train_id in self.LABEL_MAPPING.items():
            mapped_mask[mask_np == original_id] = train_id
        return mapped_mask

    def __getitem__(self, idx):
        img_path = self.image_files[idx]

        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            print(f"Error: Image file not found at {img_path}")
            # Consider how to handle this: return dummy data or raise error.
            # For now, re-raising as it's a critical issue for a specific sample.
            raise

        mask = None  # Initialize mask variable
        if self.split != "test":
            mask_path = self.mask_files[idx]
            if (
                mask_path is None
            ):  # Should not happen for train/val if __init__ logic is correct
                error_msg = f"Error: Mask path is None for image {img_path} in split {self.split}, but masks are expected."
                print(error_msg)
                raise ValueError(error_msg)
            try:
                mask_pil_original_ids = Image.open(
                    mask_path
                )  # This is a single channel image with original label IDs
            except FileNotFoundError:
                print(f"Error: Mask file not found at {mask_path}")
                raise

            # Map original IDs to train IDs (0-18, or 255 for ignore)
            mask_np_train_ids = self._map_labels(mask_pil_original_ids)
            # Convert the NumPy array of train_ids back to a PIL Image for subsequent transforms
            mask = Image.fromarray(
                mask_np_train_ids, mode="L"
            )  # 'L' mode for single channel
        else:  # For test set, mask remains None
            pass

        # Apply common transforms (e.g., resizing, random crop, random horizontal flip)
        # These transforms must be applied consistently to both image and mask.
        if self.common_transforms:
            if mask is not None:  # If we have a mask (train/val)
                image, mask = self.common_transforms(image, mask)
            else:  # For test set, mask is None. common_transforms should handle this.
                # A robust common_transform would check if mask is None.
                # For simplicity, if it expects a mask, we might need to pass a dummy one or adapt common_transforms.
                # Example: image = self.common_transforms(image, None) if it supports it.
                # Or, if it must receive a mask:
                temp_dummy_mask = Image.new("L", image.size, 0)  # Create a dummy mask
                image, _ = self.common_transforms(
                    image, temp_dummy_mask
                )  # Apply transform, ignore dummy mask output

        # Apply image-specific transforms (e.g., ToTensor, Normalize)
        if self.image_transforms:
            image = self.image_transforms(image)  # Should output a tensor

        # Apply target-specific transforms to the mask (which is PIL Image of train_ids)
        # and then convert to LongTensor.
        if mask is not None:  # If mask is available (train/val splits)
            if self.target_transforms:
                mask = self.target_transforms(mask)  # This might return PIL or Tensor

            # Ensure mask is a PyTorch tensor of the correct type (Long) and shape (H, W)
            if isinstance(
                mask, Image.Image
            ):  # If target_transforms returned a PIL Image
                # Convert PIL Image (containing train_ids) to NumPy array, then to PyTorch tensor
                # The values are already train_ids (0-18, 255), so direct conversion is fine.
                mask_np_final = np.array(
                    mask, dtype=np.int64
                )  # Use int64 for LongTensor compatibility
                mask = torch.from_numpy(mask_np_final)  # Shape (H,W)
            elif isinstance(mask, torch.Tensor):
                # If target_transforms already made it a tensor, ensure correct type and shape
                if mask.ndim == 3 and mask.shape[0] == 1:  # If (1, H, W)
                    mask = mask.squeeze(0)  # Make it (H, W)
                mask = mask.to(torch.long)  # Ensure it's LongTensor
            else:
                # This case should ideally not be reached if transforms are standard.
                raise TypeError(
                    f"Mask is of unexpected type: {type(mask)} after target transforms."
                )

            # At this point, mask should be a 2D tensor (H,W) of type Long.

        else:  # For test set, mask was initialized to None and remains None.
            # Create a dummy mask if the pipeline strictly requires a mask tensor output.
            # This dummy mask will contain ignore_labels.
            if isinstance(image, torch.Tensor):  # Image should be a tensor by now
                # Create dummy mask with dimensions matching the transformed image
                dummy_h, dummy_w = image.shape[1], image.shape[2]  # C, H, W
                mask = torch.full(
                    (dummy_h, dummy_w), self.CITYSCAPES_IGNORE_LABEL, dtype=torch.long
                )
            else:
                # This is an issue if image is not transformed to tensor before this point.
                # It implies image_transforms was not set or didn't include ToTensor.
                raise TypeError(
                    "Image is not a tensor when creating dummy mask for test set. Check image_transforms."
                )

        return image, mask
