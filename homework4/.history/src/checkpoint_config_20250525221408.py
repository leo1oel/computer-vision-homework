#!/usr/bin/env python3
"""
Checkpoint Configuration for Storage Optimization

This module provides flexible checkpoint saving strategies to optimize storage usage
while maintaining training recovery capabilities.
"""


class CheckpointConfig:
    """Configuration for checkpoint saving strategy."""

    def __init__(self, strategy="optimized"):
        """
        Initialize checkpoint configuration.

        Args:
            strategy (str): Checkpoint saving strategy
                - "all": Save every epoch (original behavior)
                - "optimized": Save selectively (recommended)
                - "minimal": Save only best model
                - "custom": Use custom rules
        """
        self.strategy = strategy
        self.setup_strategy()

    def setup_strategy(self):
        """Setup checkpoint saving rules based on strategy."""

        if self.strategy == "all":
            # Original behavior - save every epoch
            self.save_every_epoch = True
            self.save_best_only = False
            self.save_last_n = None
            self.save_every_n = None
            self.cleanup_old = False
            self.keep_last = None

        elif self.strategy == "optimized":
            # Recommended for most cases
            self.save_every_epoch = False
            self.save_best_only = False
            self.save_last_n = 3  # Last 3 epochs
            self.save_every_n = 20  # Every 20 epochs
            self.save_first_n = 5  # First 5 epochs
            self.cleanup_old = True
            self.keep_last = 5  # Keep last 5 regular checkpoints

        elif self.strategy == "minimal":
            # Minimal storage - only best model
            self.save_every_epoch = False
            self.save_best_only = True
            self.save_last_n = 1  # Only last epoch
            self.save_every_n = None
            self.cleanup_old = True
            self.keep_last = 1

        elif self.strategy == "custom":
            # Will be set manually
            pass

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def should_save_checkpoint(self, epoch, total_epochs, is_best=False):
        """
        Determine if checkpoint should be saved for this epoch.

        Args:
            epoch (int): Current epoch (0-indexed)
            total_epochs (int): Total number of epochs
            is_best (bool): Whether this is the best model so far

        Returns:
            tuple: (save_regular, save_best)
        """
        # Always save best model (unless minimal strategy with save_best_only=False)
        save_best = is_best

        # Determine if regular checkpoint should be saved
        save_regular = False

        if self.strategy == "all":
            save_regular = True

        elif self.strategy == "minimal":
            save_regular = epoch == total_epochs - 1  # Only last epoch

        else:  # optimized or custom
            # Check various conditions
            conditions = []

            # Last N epochs
            if hasattr(self, "save_last_n") and self.save_last_n:
                conditions.append(epoch >= total_epochs - self.save_last_n)

            # Every N epochs
            if hasattr(self, "save_every_n") and self.save_every_n:
                conditions.append(epoch % self.save_every_n == 0)

            # First N epochs
            if hasattr(self, "save_first_n") and self.save_first_n:
                conditions.append(epoch < self.save_first_n)

            # Save if any condition is met
            save_regular = any(conditions)

        return save_regular, save_best

    def get_storage_estimate(self, total_epochs, model_size_mb=500):
        """
        Estimate storage requirements for the checkpoint strategy.

        Args:
            total_epochs (int): Total number of epochs
            model_size_mb (float): Estimated model size in MB

        Returns:
            dict: Storage estimates
        """
        if self.strategy == "all":
            regular_checkpoints = total_epochs

        elif self.strategy == "minimal":
            regular_checkpoints = 1  # Only last epoch

        else:  # optimized or custom
            regular_checkpoints = 0

            # Count checkpoints that would be saved
            for epoch in range(total_epochs):
                save_regular, _ = self.should_save_checkpoint(epoch, total_epochs)
                if save_regular:
                    regular_checkpoints += 1

            # Account for cleanup
            if hasattr(self, "keep_last") and self.keep_last:
                regular_checkpoints = min(regular_checkpoints, self.keep_last)

        # Calculate storage
        best_model_storage = model_size_mb  # Always keep best model
        regular_storage = regular_checkpoints * model_size_mb
        total_storage = best_model_storage + regular_storage

        return {
            "best_model_mb": best_model_storage,
            "regular_checkpoints": regular_checkpoints,
            "regular_storage_mb": regular_storage,
            "total_storage_mb": total_storage,
            "total_storage_gb": total_storage / 1024,
        }

    def print_strategy_info(self, total_epochs=200, model_size_mb=500):
        """Print information about the checkpoint strategy."""
        print(f"\n📁 Checkpoint Strategy: {self.strategy.upper()}")
        print("=" * 50)

        if self.strategy == "all":
            print("• Save every epoch")
            print("• No cleanup")

        elif self.strategy == "minimal":
            print("• Save only best model")
            print("• Save last epoch only")
            print("• Automatic cleanup")

        else:
            print("• Save best model always")
            if hasattr(self, "save_last_n") and self.save_last_n:
                print(f"• Save last {self.save_last_n} epochs")
            if hasattr(self, "save_every_n") and self.save_every_n:
                print(f"• Save every {self.save_every_n} epochs")
            if hasattr(self, "save_first_n") and self.save_first_n:
                print(f"• Save first {self.save_first_n} epochs")
            if hasattr(self, "cleanup_old") and self.cleanup_old:
                print(
                    f"• Keep last {getattr(self, 'keep_last', 'N/A')} regular checkpoints"
                )

        # Storage estimate
        storage = self.get_storage_estimate(total_epochs, model_size_mb)
        print(f"\n💾 Storage Estimate (for {total_epochs} epochs):")
        print(f"• Regular checkpoints: {storage['regular_checkpoints']}")
        print(f"• Total storage: {storage['total_storage_gb']:.1f} GB")

        # Comparison with "all" strategy
        all_storage = total_epochs * model_size_mb / 1024
        savings = (all_storage - storage["total_storage_gb"]) / all_storage * 100
        print(f"• Storage savings: {savings:.1f}% vs saving all epochs")


# Predefined configurations
CHECKPOINT_STRATEGIES = {
    "all": CheckpointConfig("all"),
    "optimized": CheckpointConfig("optimized"),
    "minimal": CheckpointConfig("minimal"),
}


def get_checkpoint_config(strategy="optimized"):
    """Get a checkpoint configuration."""
    if strategy in CHECKPOINT_STRATEGIES:
        return CHECKPOINT_STRATEGIES[strategy]
    else:
        return CheckpointConfig(strategy)


if __name__ == "__main__":
    # Demo different strategies
    print("🔍 Checkpoint Strategy Comparison")
    print("=" * 60)

    strategies = ["all", "optimized", "minimal"]

    for strategy in strategies:
        config = CheckpointConfig(strategy)
        config.print_strategy_info(total_epochs=200, model_size_mb=500)
        print()
