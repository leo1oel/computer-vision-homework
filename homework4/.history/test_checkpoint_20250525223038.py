#!/usr/bin/env python3
"""
Test script to verify checkpoint configuration works correctly.
"""

import sys

# Add src directory to path
sys.path.append("src")

from checkpoint_config import get_checkpoint_config


def test_checkpoint_strategies():
    """Test different checkpoint strategies."""
    print("🧪 Testing Checkpoint Strategies")
    print("=" * 50)

    strategies = ["all", "optimized", "minimal"]

    for strategy in strategies:
        print(f"\n📋 Testing strategy: {strategy}")
        config = get_checkpoint_config(strategy)

        # Test with 100 epochs
        total_epochs = 100
        saved_epochs = []

        for epoch in range(total_epochs):
            save_regular, save_best = config.should_save_checkpoint(
                epoch,
                total_epochs,
                is_best=(epoch == 50),  # Best at epoch 50
            )

            if save_regular:
                saved_epochs.append(epoch)
            if save_best:
                print(f"   Best model saved at epoch {epoch}")

        print(
            f"   Regular checkpoints saved at epochs: {saved_epochs[:10]}{'...' if len(saved_epochs) > 10 else ''}"
        )
        print(f"   Total regular checkpoints: {len(saved_epochs)}")

        # Storage estimate
        storage = config.get_storage_estimate(total_epochs, model_size_mb=500)
        print(f"   Estimated storage: {storage['total_storage_gb']:.1f} GB")
        print(
            f"   Storage savings: {(1 - storage['total_storage_gb'] / (total_epochs * 0.5)) * 100:.1f}%"
        )


if __name__ == "__main__":
    test_checkpoint_strategies()

    print("\n🎯 Recommended usage:")
    print('Set "checkpoint_strategy": "optimized" in your config for best balance')
    print('Use "minimal" for maximum storage savings')
    print('Use "all" only if you need every epoch for analysis')
