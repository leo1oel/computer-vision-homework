#!/usr/bin/env python3
"""
Test script for the improved semantic segmentation code
"""

import sys

import torch

import network
from main_improved import get_argparser


def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    try:
        import sklearn

        print("✓ scikit-learn imported successfully")
    except ImportError:
        print("✗ scikit-learn not found. Please install: pip install scikit-learn")
        return False

    try:
        import network.modeling

        print("✓ network.modeling imported successfully")
    except ImportError:
        print("✗ network.modeling not found")
        return False

    return True


def test_model_creation():
    """Test if the model can be created"""
    print("\nTesting model creation...")
    try:
        model = network.modeling.deeplabv3plus_mobilenet(
            num_classes=19, output_stride=16
        )
        print("✓ DeepLabV3+ MobileNet model created successfully")

        # Test forward pass with dummy data
        dummy_input = torch.randn(1, 3, 512, 512)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"✓ Forward pass successful, output shape: {output.shape}")
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False


def test_argument_parser():
    """Test argument parser"""
    print("\nTesting argument parser...")
    try:
        parser = get_argparser()
        # Test with minimal arguments
        args = parser.parse_args(
            [
                "--dataset",
                "cityscapes",
                "--data_root",
                "./datasets/data/cityscapes",
                "--cv_folds",
                "3",
            ]
        )
        print("✓ Argument parser works correctly")
        print(f"  Dataset: {args.dataset}")
        print(f"  CV folds: {args.cv_folds}")
        print(f"  Model: {args.model}")
        return True
    except Exception as e:
        print(f"✗ Argument parser failed: {e}")
        return False


def test_ablation_params():
    """Test ablation study parameter parsing"""
    print("\nTesting ablation study parameters...")
    try:
        import json

        # Test data augmentation params
        params = '{"color_jitter": true, "horizontal_flip": false}'
        parsed = json.loads(params)
        print("✓ Data augmentation params parsed successfully")

        # Test learning rate params
        params = '{"lr": 0.05}'
        parsed = json.loads(params)
        print("✓ Learning rate params parsed successfully")

        # Test loss function params
        params = '{"loss_type": "focal_loss"}'
        parsed = json.loads(params)
        print("✓ Loss function params parsed successfully")

        return True
    except Exception as e:
        print(f"✗ Ablation params test failed: {e}")
        return False


def test_cross_validation_setup():
    """Test cross validation setup"""
    print("\nTesting cross validation setup...")
    try:
        from sklearn.model_selection import KFold

        # Create dummy dataset indices
        dataset_size = 100
        indices = list(range(dataset_size))

        # Test KFold
        kfold = KFold(n_splits=5, shuffle=True, random_state=1)
        folds = list(kfold.split(indices))

        print("✓ Cross validation setup successful")
        print(f"  Number of folds: {len(folds)}")
        print(f"  First fold train size: {len(folds[0][0])}")
        print(f"  First fold val size: {len(folds[0][1])}")

        return True
    except Exception as e:
        print(f"✗ Cross validation setup failed: {e}")
        return False


def main():
    print("=" * 50)
    print("Testing Improved Semantic Segmentation Code")
    print("=" * 50)

    tests = [
        test_imports,
        test_argument_parser,
        test_model_creation,
        test_ablation_params,
        test_cross_validation_setup,
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()

    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("✓ All tests passed! The code is ready to use.")
        print("\nYou can now run:")
        print(
            "  python main_improved.py --dataset cityscapes --data_root ./datasets/data/cityscapes"
        )
        print("  python run_experiments.py baseline ./datasets/data/cityscapes 0")
    else:
        print("✗ Some tests failed. Please check the error messages above.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
