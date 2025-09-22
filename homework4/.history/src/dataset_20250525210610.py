# src/dataset.py
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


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
    ):
        """
        Args:
            data_root (str): Path to Cityscapes dataset root directory
            split (str): 'train', 'val', or 'test'
            image_transforms (callable, optional): Transform to be applied on images
            target_transforms (callable, optional): Transform to be applied on masks
        """
        self.data_root = Path(data_root)
        self.split = split
        self.image_transforms = image_transforms
        self.target_transforms = target_transforms

        # Set up paths
        self.img_dir = self.data_root / "leftImg8bit" / split
        self.mask_dir = self.data_root / "gtFine" / split

        # Get all image and mask files
        self.image_files = []
        self.mask_files = []

        # Walk through the directory structure
        for city_dir in self.img_dir.iterdir():
            if city_dir.is_dir():
                for img_file in city_dir.glob("*.png"):
                    # Get corresponding mask file
                    mask_file = (
                        self.mask_dir
                        / city_dir.name
                        / img_file.name.replace(
                            "leftImg8bit.png", "gtFine_labelIds.png"
                        )
                    )
                    if mask_file.exists():
                        self.image_files.append(img_file)
                        self.mask_files.append(mask_file)

        print(f"Found {len(self.image_files)} images for split '{split}'.")
        print(f"Found {len(self.mask_files)} corresponding masks for split '{split}'.")

        if len(self.image_files) == 0:
            raise RuntimeError(
                f"Found 0 images in {self.img_dir}. Please check the data path."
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
        # Load image and mask
        img_path = self.image_files[idx]
        mask_path = self.mask_files[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        # Apply transforms if specified
        if self.image_transforms:
            image = self.image_transforms(image)
        else:
            # Default transforms if none specified
            image = T.Compose(
                [
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )(image)

        if self.target_transforms:
            mask = self.target_transforms(mask)
        else:
            # Default transform for mask: convert to tensor
            mask = torch.from_numpy(np.array(mask)).long()

        return image, mask

    @staticmethod
    def get_class_names():
        """
        Returns a list of class names.
        """
        return [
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

    @staticmethod
    def get_class_colors():
        """
        Returns a list of RGB colors for each class.
        """
        return CityscapesDataset.CITYSCAPES_COLORS
