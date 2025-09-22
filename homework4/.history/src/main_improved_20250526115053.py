import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import KFold
from torch.utils import data
from tqdm import tqdm

import network
import utils
from datasets import Cityscapes, VOCSegmentation
from experiment_logger import create_experiment_logger
from metrics import StreamSegMetrics
from utils import ext_transforms as et
from utils.visualizer import Visualizer


def get_argparser():
    parser = argparse.ArgumentParser()

    # Dataset Options
    parser.add_argument(
        "--data_root", type=str, default="./datasets/data", help="path to Dataset"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cityscapes",
        choices=["voc", "cityscapes"],
        help="Name of dataset",
    )
    parser.add_argument(
        "--num_classes", type=int, default=None, help="num classes (default: None)"
    )

    # Model Options (simplified to best model only)
    parser.add_argument(
        "--model",
        type=str,
        default="deeplabv3plus_mobilenet",
        help="model name (fixed to best performing model)",
    )
    parser.add_argument(
        "--separable_conv",
        action="store_true",
        default=False,
        help="apply separable conv to decoder and aspp",
    )
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16])

    # Cross Validation Options
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=5,
        help="number of cross validation folds (default: 5)",
    )
    parser.add_argument(
        "--current_fold",
        type=int,
        default=None,
        help="current fold to train (0 to cv_folds-1), if None train all folds",
    )

    # Training Options
    parser.add_argument("--test_only", action="store_true", default=False)
    parser.add_argument(
        "--save_val_results",
        action="store_true",
        default=False,
        help='save segmentation results to "./results"',
    )
    parser.add_argument(
        "--total_itrs", type=int, default=20000, help="total iterations (default: 20k)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.1, help="learning rate (default: 0.1)"
    )
    parser.add_argument(
        "--lr_policy",
        type=str,
        default="poly",
        choices=["poly", "step"],
        help="learning rate scheduler policy",
    )
    parser.add_argument("--step_size", type=int, default=10000)
    parser.add_argument(
        "--crop_val",
        action="store_true",
        default=False,
        help="crop validation (default: False)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=16, help="batch size (default: 16)"
    )
    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=4,
        help="batch size for validation (default: 4)",
    )
    parser.add_argument("--crop_size", type=int, default=768)

    parser.add_argument(
        "--ckpt", default=None, type=str, help="restore from checkpoint"
    )
    parser.add_argument("--continue_training", action="store_true", default=False)

    # Loss Options
    parser.add_argument(
        "--loss_type",
        type=str,
        default="cross_entropy",
        choices=["cross_entropy", "focal_loss"],
        help="loss type",
    )

    # System Options
    parser.add_argument("--gpu_id", type=str, default="0", help="GPU ID")
    parser.add_argument(
        "--weight_decay", type=float, default=1e-4, help="weight decay (default: 1e-4)"
    )
    parser.add_argument(
        "--random_seed", type=int, default=1, help="random seed (default: 1)"
    )
    parser.add_argument(
        "--print_interval",
        type=int,
        default=10,
        help="print interval of loss (default: 10)",
    )
    parser.add_argument(
        "--val_interval",
        type=int,
        default=500,
        help="iteration interval for eval (default: 500)",
    )

    # Visualization Options
    parser.add_argument(
        "--enable_vis",
        action="store_true",
        default=False,
        help="use visdom for visualization",
    )
    parser.add_argument("--vis_port", type=str, default="28333", help="port for visdom")
    parser.add_argument("--vis_env", type=str, default="main", help="env for visdom")
    parser.add_argument(
        "--vis_num_samples",
        type=int,
        default=8,
        help="number of samples for visualization (default: 8)",
    )

    # Ablation Study Options
    parser.add_argument(
        "--ablation_study",
        type=str,
        default=None,
        choices=["data_augmentation", "loss_function", "learning_rate", "batch_size"],
        help="type of ablation study to perform",
    )
    parser.add_argument(
        "--ablation_params",
        type=str,
        default=None,
        help="JSON string of parameters for ablation study",
    )

    return parser


def get_dataset_with_indices(opts, indices=None):
    """Dataset with optional subset indices for cross validation"""

    if opts.dataset == "voc":
        train_transform = et.ExtCompose(
            [
                et.ExtRandomScale((0.5, 2.0)),
                et.ExtRandomCrop(
                    size=(opts.crop_size, opts.crop_size), pad_if_needed=True
                ),
                et.ExtRandomHorizontalFlip(),
                et.ExtToTensor(),
                et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        if opts.crop_val:
            val_transform = et.ExtCompose(
                [
                    et.ExtResize(opts.crop_size),
                    et.ExtCenterCrop(opts.crop_size),
                    et.ExtToTensor(),
                    et.ExtNormalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
        else:
            val_transform = et.ExtCompose(
                [
                    et.ExtToTensor(),
                    et.ExtNormalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )

        full_dataset = VOCSegmentation(
            root=opts.data_root,
            year="2012",
            image_set="train",
            download=False,
            transform=train_transform,
        )
        val_dst = VOCSegmentation(
            root=opts.data_root,
            year="2012",
            image_set="val",
            download=False,
            transform=val_transform,
        )

    elif opts.dataset == "cityscapes":
        # Base transforms
        base_transforms = [
            et.ExtRandomCrop(size=(opts.crop_size, opts.crop_size)),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]

        # Add data augmentation based on ablation study
        if opts.ablation_study == "data_augmentation":
            ablation_params = (
                json.loads(opts.ablation_params) if opts.ablation_params else {}
            )
            if ablation_params.get("color_jitter", True):
                base_transforms.insert(
                    -2, et.ExtColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)
                )
            if ablation_params.get("horizontal_flip", True):
                base_transforms.insert(-2, et.ExtRandomHorizontalFlip())
        else:
            # Default augmentations
            base_transforms.insert(
                -2, et.ExtColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)
            )
            base_transforms.insert(-2, et.ExtRandomHorizontalFlip())

        train_transform = et.ExtCompose(base_transforms)

        val_transform = et.ExtCompose(
            [
                et.ExtToTensor(),
                et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        full_dataset = Cityscapes(
            root=opts.data_root, split="train", transform=train_transform
        )
        val_dst = Cityscapes(root=opts.data_root, split="val", transform=val_transform)

    # Create subset if indices provided (for cross validation)
    if indices is not None:
        train_dst = torch.utils.data.Subset(full_dataset, indices)
    else:
        train_dst = full_dataset

    return train_dst, val_dst


def validate(opts, model, loader, device, metrics, ret_samples_ids=None):
    """Validation function"""
    metrics.reset()
    ret_samples = []

    if opts.save_val_results:
        if not os.path.exists("results"):
            os.mkdir("results")
        denorm = utils.Denormalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        img_id = 0

    with torch.no_grad():
        for i, (images, labels) in tqdm(enumerate(loader), desc="Validating"):
            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            outputs = model(images)
            preds = outputs.detach().max(dim=1)[1].cpu().numpy()
            targets = labels.cpu().numpy()

            metrics.update(targets, preds)

            if ret_samples_ids is not None and i in ret_samples_ids:
                ret_samples.append(
                    (images[0].detach().cpu().numpy(), targets[0], preds[0])
                )

            if opts.save_val_results:
                for j in range(len(images)):
                    image = images[j].detach().cpu().numpy()
                    target = targets[j]
                    pred = preds[j]

                    image = (denorm(image) * 255).transpose(1, 2, 0).astype(np.uint8)
                    target = loader.dataset.decode_target(target).astype(np.uint8)
                    pred = loader.dataset.decode_target(pred).astype(np.uint8)

                    Image.fromarray(image).save("results/%d_image.png" % img_id)
                    Image.fromarray(target).save("results/%d_target.png" % img_id)
                    Image.fromarray(pred).save("results/%d_pred.png" % img_id)
                    img_id += 1

    score = metrics.get_results()
    return score, ret_samples


def train_single_fold(opts, fold_idx, train_indices, val_indices=None, logger=None):
    """Train a single fold"""
    print(f"\n=== Training Fold {fold_idx + 1}/{opts.cv_folds} ===")

    # Setup device
    os.environ["CUDA_VISIBLE_DEVICES"] = opts.gpu_id
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: %s" % device)

    # Setup random seed
    torch.manual_seed(opts.random_seed + fold_idx)
    np.random.seed(opts.random_seed + fold_idx)
    random.seed(opts.random_seed + fold_idx)

    # Setup dataloader
    train_dst, val_dst = get_dataset_with_indices(opts, train_indices)

    # Adjust batch size for ablation study
    batch_size = opts.batch_size
    if opts.ablation_study == "batch_size":
        ablation_params = (
            json.loads(opts.ablation_params) if opts.ablation_params else {}
        )
        batch_size = ablation_params.get("batch_size", opts.batch_size)

    train_loader = data.DataLoader(
        train_dst, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True
    )
    val_loader = data.DataLoader(
        val_dst, batch_size=opts.val_batch_size, shuffle=False, num_workers=2
    )

    print(
        "Fold %d - Train set: %d, Val set: %d"
        % (fold_idx + 1, len(train_dst), len(val_dst))
    )

    # Setup model (only deeplabv3plus_mobilenet)
    model = network.modeling.deeplabv3plus_mobilenet(
        num_classes=opts.num_classes, output_stride=opts.output_stride
    )

    if opts.separable_conv:
        network.convert_to_separable_conv(model.classifier)
    utils.set_bn_momentum(model.backbone, momentum=0.01)

    # Setup metrics
    metrics = StreamSegMetrics(opts.num_classes)

    # Setup optimizer with ablation study support
    lr = opts.lr
    if opts.ablation_study == "learning_rate":
        ablation_params = (
            json.loads(opts.ablation_params) if opts.ablation_params else {}
        )
        lr = ablation_params.get("lr", opts.lr)

    optimizer = torch.optim.SGD(
        params=[
            {"params": model.backbone.parameters(), "lr": 0.1 * lr},
            {"params": model.classifier.parameters(), "lr": lr},
        ],
        lr=lr,
        momentum=0.9,
        weight_decay=opts.weight_decay,
    )

    # Setup scheduler
    if opts.lr_policy == "poly":
        scheduler = utils.PolyLR(optimizer, opts.total_itrs, power=0.9)
    elif opts.lr_policy == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=opts.step_size, gamma=0.1
        )

    # Setup criterion with ablation study support
    if opts.ablation_study == "loss_function":
        ablation_params = (
            json.loads(opts.ablation_params) if opts.ablation_params else {}
        )
        loss_type = ablation_params.get("loss_type", opts.loss_type)
    else:
        loss_type = opts.loss_type

    if loss_type == "focal_loss":
        criterion = utils.FocalLoss(ignore_index=255, size_average=True)
    elif loss_type == "cross_entropy":
        criterion = nn.CrossEntropyLoss(ignore_index=255, reduction="mean")

    # Setup visualization
    vis = None
    if opts.enable_vis:
        try:
            vis_env = f"{opts.vis_env}_fold_{fold_idx}"
            vis = Visualizer(port=opts.vis_port, env=vis_env)
            vis.vis_table("Options", vars(opts))
            print(f"✓ Visdom visualization enabled on port {opts.vis_port}")
        except Exception as e:
            print(
                f"⚠️  Warning: Failed to connect to Visdom server on port {opts.vis_port}"
            )
            print(f"   Error: {e}")
            print("   Continuing without visualization...")
            vis = None

    model = nn.DataParallel(model)
    model.to(device)

    # Create checkpoint directory
    utils.mkdir("checkpoints")

    # Training loop
    best_score = 0.0
    cur_itrs = 0
    interval_loss = 0

    vis_sample_id = (
        np.random.randint(0, len(val_loader), opts.vis_num_samples, np.int32)
        if opts.enable_vis
        else None
    )
    denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    model.train()
    while cur_itrs < opts.total_itrs:
        for images, labels in train_loader:
            cur_itrs += 1

            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            np_loss = loss.detach().cpu().numpy()
            interval_loss += np_loss

            if vis is not None:
                vis.vis_scalar("Loss", cur_itrs, np_loss)

            # Log metrics to experiment logger
            if logger is not None:
                current_lr = optimizer.param_groups[0]["lr"]
                logger.log_metrics(
                    cur_itrs,
                    {"loss": np_loss, "learning_rate": current_lr},
                    fold=fold_idx,
                )

            if cur_itrs % opts.print_interval == 0:
                interval_loss = interval_loss / opts.print_interval
                print(
                    "Fold %d, Itrs %d/%d, Loss=%f"
                    % (fold_idx + 1, cur_itrs, opts.total_itrs, interval_loss)
                )
                interval_loss = 0.0

            if cur_itrs % opts.val_interval == 0:
                print("Validation...")
                model.eval()
                val_score, ret_samples = validate(
                    opts=opts,
                    model=model,
                    loader=val_loader,
                    device=device,
                    metrics=metrics,
                    ret_samples_ids=vis_sample_id,
                )
                print(metrics.to_str(val_score))

                # Log validation metrics to experiment logger
                if logger is not None:
                    logger.log_metrics(
                        cur_itrs,
                        {
                            "val_miou": val_score["Mean IoU"],
                            "val_acc": val_score["Overall Acc"],
                        },
                        fold=fold_idx,
                    )

                if val_score["Mean IoU"] > best_score:
                    best_score = val_score["Mean IoU"]
                    # Save best model for this fold
                    torch.save(
                        {
                            "fold": fold_idx,
                            "cur_itrs": cur_itrs,
                            "model_state": model.module.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "scheduler_state": scheduler.state_dict(),
                            "best_score": best_score,
                            "val_score": val_score,
                        },
                        f"checkpoints/best_fold_{fold_idx}.pth",
                    )

                if vis is not None:
                    vis.vis_scalar(
                        "[Val] Overall Acc", cur_itrs, val_score["Overall Acc"]
                    )
                    vis.vis_scalar("[Val] Mean IoU", cur_itrs, val_score["Mean IoU"])
                    vis.vis_table("[Val] Class IoU", val_score["Class IoU"])

                    for k, (img, target, lbl) in enumerate(ret_samples):
                        img = (denorm(img) * 255).astype(np.uint8)
                        target = (
                            train_dst.dataset.decode_target(target)
                            .transpose(2, 0, 1)
                            .astype(np.uint8)
                        )
                        lbl = (
                            train_dst.dataset.decode_target(lbl)
                            .transpose(2, 0, 1)
                            .astype(np.uint8)
                        )
                        concat_img = np.concatenate((img, target, lbl), axis=2)
                        vis.vis_image("Sample %d" % k, concat_img)

                model.train()

            scheduler.step()

            if cur_itrs >= opts.total_itrs:
                break

    return best_score, val_score


def cross_validation_training(opts):
    """Perform cross validation training"""
    print(f"Starting {opts.cv_folds}-fold cross validation")

    # Create experiment logger
    logger = create_experiment_logger(opts, "cross_validation")

    # Get full dataset to create folds
    full_train_dst, _ = get_dataset_with_indices(opts)
    dataset_size = len(full_train_dst)
    indices = list(range(dataset_size))

    fold_results = []

    # Handle single fold case (no cross validation)
    if opts.cv_folds == 1:
        print("Single fold training (no cross validation)")
        start_time = time.time()
        best_score, val_score = train_single_fold(opts, 0, indices, None, logger)
        fold_time = time.time() - start_time

        fold_result = {
            "fold": 0,
            "best_miou": best_score,
            "final_scores": val_score,
            "training_time": fold_time,
        }
        fold_results.append(fold_result)

        # Log fold result to experiment logger
        logger.log_fold_result(0, fold_result)

        print(
            f"Training completed - Best mIoU: {best_score:.4f}, Time: {fold_time:.2f}s"
        )
        else:
        # Create cross validation splits
        kfold = KFold(
            n_splits=opts.cv_folds, shuffle=True, random_state=opts.random_seed
        )

        for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(indices)):
            if opts.current_fold is not None and fold_idx != opts.current_fold:
                continue

            start_time = time.time()
            best_score, val_score = train_single_fold(
                opts, fold_idx, train_indices, val_indices, logger
            )
            fold_time = time.time() - start_time

            fold_result = {
                "fold": fold_idx,
                "best_miou": best_score,
                "final_scores": val_score,
                "training_time": fold_time,
            }
            fold_results.append(fold_result)
            
            # Log fold result to experiment logger
            logger.log_fold_result(fold_idx, fold_result)

            print(
                f"Fold {fold_idx + 1} completed - Best mIoU: {best_score:.4f}, Time: {fold_time:.2f}s"
            )

    # Save cross validation results
    if opts.current_fold is None:  # Only save summary if training all folds
        cv_results = {
            "folds": fold_results,
            "mean_miou": np.mean([r["best_miou"] for r in fold_results]),
            "std_miou": np.std([r["best_miou"] for r in fold_results]),
            "ablation_study": opts.ablation_study,
            "ablation_params": opts.ablation_params,
            "opts": vars(opts),
        }

        results_file = f"cv_results_{opts.ablation_study or 'baseline'}.json"
        with open(results_file, "w") as f:
            json.dump(cv_results, f, indent=2)

        print("\nCross Validation Results:")
        print(
            f"Mean mIoU: {cv_results['mean_miou']:.4f} ± {cv_results['std_miou']:.4f}"
        )
        print(f"Results saved to {results_file}")

        # Generate visualizations and report
        logger.plot_training_curves()
        logger.plot_cross_validation_results()
        logger.generate_experiment_report()
        logger.save_final_results()

    return fold_results


def main():
    opts = get_argparser().parse_args()

    # Set number of classes based on dataset
    if opts.dataset.lower() == "voc":
        opts.num_classes = 21
    elif opts.dataset.lower() == "cityscapes":
        opts.num_classes = 19

    print("=" * 50)
    print("Improved Semantic Segmentation Training")
    print("=" * 50)
    print(f"Dataset: {opts.dataset}")
    print(f"Model: {opts.model}")
    print(f"Cross Validation Folds: {opts.cv_folds}")
    if opts.ablation_study:
        print(f"Ablation Study: {opts.ablation_study}")
        print(f"Ablation Params: {opts.ablation_params}")
    print("=" * 50)

    if opts.test_only:
        print("Test only mode not implemented for cross validation")
        return

    # Run cross validation training
    cross_validation_training(opts)


if __name__ == "__main__":
    main()
