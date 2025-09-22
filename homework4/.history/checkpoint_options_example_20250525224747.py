#!/usr/bin/env python3
"""
Checkpoint Saving Options Example

This script demonstrates the different checkpoint saving strategies available.
"""

from src.train import CONFIG as DEFAULT_CONFIG


def show_checkpoint_options():
    """Show different checkpoint saving configurations."""

    print("🔧 Checkpoint Saving Options")
    print("=" * 50)

    # Option 1: Only save best checkpoint (default, recommended)
    config_best_only = DEFAULT_CONFIG.copy()
    config_best_only.update(
        {
            "save_only_best": True,
            "save_every_n_epochs": None,
        }
    )

    print("\n1. 💾 Save Only Best Checkpoint (Recommended)")
    print("   - Saves disk space")
    print("   - Perfect for long training runs")
    print("   - Only keeps the model with highest validation MIoU")
    print("   Configuration:")
    print("   save_only_best: True")
    print("   save_every_n_epochs: None")

    # Option 2: Save every N epochs + best
    config_periodic = DEFAULT_CONFIG.copy()
    config_periodic.update(
        {
            "save_only_best": True,  # Still save best
            "save_every_n_epochs": 10,  # Also save every 10 epochs
        }
    )

    print("\n2. 📅 Save Every N Epochs + Best")
    print("   - Saves best checkpoint")
    print("   - Also saves checkpoint every N epochs")
    print("   - Good for monitoring training progress")
    print("   - Allows resuming from specific epochs")
    print("   Configuration:")
    print("   save_only_best: True")
    print("   save_every_n_epochs: 10")

    # Option 3: Save every epoch (not recommended for long training)
    config_all_epochs = DEFAULT_CONFIG.copy()
    config_all_epochs.update(
        {
            "save_only_best": False,
            "save_every_n_epochs": None,
        }
    )

    print("\n3. 💿 Save Every Epoch (Not Recommended)")
    print("   - Saves checkpoint after every epoch")
    print("   - Uses a lot of disk space")
    print("   - Only use for short experiments or debugging")
    print("   Configuration:")
    print("   save_only_best: False")
    print("   save_every_n_epochs: None")

    print("\n" + "=" * 50)
    print("💡 Recommendations:")
    print("   • For ablation studies: Use Option 1 (save_only_best=True)")
    print("   • For long training runs: Use Option 1")
    print("   • For monitoring progress: Use Option 2 with N=10-20")
    print("   • For debugging: Use Option 3 (short runs only)")

    print("\n📊 Disk Space Comparison (for 100 epochs):")
    print("   • Option 1: ~1 checkpoint file (~500MB)")
    print("   • Option 2 (N=10): ~11 checkpoint files (~5.5GB)")
    print("   • Option 3: ~100 checkpoint files (~50GB)")


def example_training_commands():
    """Show example training commands with different checkpoint options."""

    print("\n🚀 Example Training Commands")
    print("=" * 50)

    print("\n1. Quick experiment (save only best):")
    print("python src/quick_improve.py --data_root /path/to/cityscapes --epochs 50")
    print("   → Uses save_only_best=True by default")

    print("\n2. Best model training (save only best):")
    print("python src/train_best_model.py --data_root /path/to/cityscapes --epochs 200")
    print("   → Uses save_only_best=True by default")

    print("\n3. Ablation study (save only best):")
    print(
        "python src/comprehensive_ablation.py --data_root /path/to/cityscapes --epochs 100"
    )
    print("   → Uses save_only_best=True by default")

    print("\n4. Custom training with periodic saves:")
    print("python src/main.py train --data_root /path/to/cityscapes --epochs 100")
    print("   → Modify CONFIG in train.py:")
    print("     save_only_best: True")
    print("     save_every_n_epochs: 20")


def calculate_disk_usage():
    """Calculate estimated disk usage for different checkpoint strategies."""

    print("\n💾 Disk Usage Calculator")
    print("=" * 50)

    # Assumptions
    model_size_mb = 500  # Approximate size of a large model checkpoint

    scenarios = [
        ("Quick experiment (50 epochs, best only)", 50, True, None),
        ("Best model training (200 epochs, best only)", 200, True, None),
        ("Ablation study (100 epochs, best only)", 100, True, None),
        ("Long training with periodic saves (200 epochs, every 20)", 200, True, 20),
        ("Debug mode (20 epochs, save all)", 20, False, None),
    ]

    print(f"{'Scenario':<50} {'Checkpoints':<12} {'Disk Usage'}")
    print("-" * 80)

    for scenario, epochs, save_only_best, save_every_n in scenarios:
        if save_only_best and save_every_n is None:
            # Only best checkpoint
            num_checkpoints = 1
        elif save_only_best and save_every_n is not None:
            # Best + periodic
            num_checkpoints = 1 + (epochs // save_every_n)
        else:
            # Save all epochs
            num_checkpoints = epochs

        disk_usage_mb = num_checkpoints * model_size_mb
        disk_usage_gb = disk_usage_mb / 1024

        if disk_usage_gb < 1:
            disk_str = f"{disk_usage_mb:.0f} MB"
        else:
            disk_str = f"{disk_usage_gb:.1f} GB"

        print(f"{scenario:<50} {num_checkpoints:<12} {disk_str}")


if __name__ == "__main__":
    show_checkpoint_options()
    example_training_commands()
    calculate_disk_usage()

    print("\n✅ Checkpoint saving is now optimized!")
    print("   Your experiments will use much less disk space.")
    print("   Only the best models will be saved by default.")
