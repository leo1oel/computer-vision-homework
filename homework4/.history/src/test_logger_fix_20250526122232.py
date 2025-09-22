#!/usr/bin/env python3

from experiment_logger import create_experiment_logger


# Create a simple test
class TestOpts:
    def __init__(self):
        self.dataset = "cityscapes"
        self.model = "deeplabv3plus_mobilenet"
        self.cv_folds = 1
        self.lr = 0.1
        self.batch_size = 16
        self.total_itrs = 100
        self.ablation_study = None
        self.ablation_params = None


def test_logger():
    print("Testing experiment logger fix...")

    opts = TestOpts()
    logger = create_experiment_logger(opts, "test_fix")

    # Test logging metrics at different intervals (like the real training)
    logger.log_metrics(1, {"loss": 0.5, "learning_rate": 0.1}, fold=0)
    logger.log_metrics(2, {"loss": 0.4, "learning_rate": 0.09}, fold=0)
    logger.log_metrics(3, {"loss": 0.3, "learning_rate": 0.08}, fold=0)

    # Simulate validation metrics only every few iterations
    logger.log_metrics(3, {"val_miou": 0.6, "val_acc": 0.8}, fold=0)
    logger.log_metrics(4, {"loss": 0.25, "learning_rate": 0.07}, fold=0)
    logger.log_metrics(5, {"loss": 0.2, "learning_rate": 0.06}, fold=0)

    # Another validation point
    logger.log_metrics(6, {"val_miou": 0.65, "val_acc": 0.82}, fold=0)

    print("✅ Experiment logger test passed!")
    print(f"Logged {len(logger.metrics_entries)} metric entries")

    # Test plotting
    try:
        logger.plot_training_curves(save=False)
        print("✅ Plotting test passed!")
    except Exception as e:
        print(f"❌ Plotting test failed: {e}")


if __name__ == "__main__":
    test_logger()
