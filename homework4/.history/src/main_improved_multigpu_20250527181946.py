#!/usr/bin/env python3
"""
Enhanced Multi-GPU Semantic Segmentation Training
Supports both DataParallel and DistributedDataParallel
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils import data
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import network
import utils
from datasets import Cityscapes, VOCSegmentation
from experiment_logger import create_experiment_logger
from metrics import StreamSegMetrics
from utils import ext_transforms as et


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

    # Model Options
    parser.add_argument(
        "--model",
        type=str,
        default="deeplabv3plus_mobilenet",
        help="model name (only deeplabv3plus_mobilenet supported)",
    )
    parser.add_argument(
        "--separable_conv",
        action="store_true",
        default=False,
        help="apply separable conv to decoder and aspp",
    )
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16])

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

    # Multi-GPU Options
    parser.add_argument(
        "--gpu_ids", type=str, default="0", help="GPU IDs (e.g., '0,1,2,3')"
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        default=False,
        help="use DistributedDataParallel instead of DataParallel",
    )
    parser.add_argument(
        "--world_size",
        type=int,
        default=1,
        help="number of processes for distributed training",
    )
    parser.add_argument("--rank", type=int, default=0, help="rank of current process")
    parser.add_argument(
        "--dist_url",
        type=str,
        default="tcp://127.0.0.1:23456",
        help="distributed training URL",
    )
    parser.add_argument(
        "--dist_backend", type=str, default="nccl", help="distributed backend"
    )

    # System Options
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

    # Cross Validation Options
    parser.add_argument(
        "--cv_folds", type=int, default=5, help="number of cross validation folds"
    )
    parser.add_argument(
        "--current_fold",
        type=int,
        default=None,
        help="train only specific fold (0-based index)",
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


def setup_distributed(rank, world_size, dist_url, dist_backend):
    """Initialize distributed training"""
    os.environ["MASTER_ADDR"] = dist_url.split("://")[1].split(":")[0]
    os.environ["MASTER_PORT"] = dist_url.split(":")[-1]

    dist.init_process_group(dist_backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    """Cleanup distributed training"""
    dist.destroy_process_group()


def get_dataset_with_indices(opts, indices=None, distributed=False, rank=0):
    """Dataset with optional subset indices for cross validation"""
    # Same dataset setup as original but with distributed sampler support

    if opts.dataset == "cityscapes":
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

    elif opts.dataset == "voc":
        # VOC dataset setup (similar to original)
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

        val_transform = et.ExtCompose(
            [
                et.ExtToTensor(),
                et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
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

    # Create subset if indices provided (for cross validation)
    if indices is not None:
        train_dst = torch.utils.data.Subset(full_dataset, indices)
    else:
        train_dst = full_dataset

    return train_dst, val_dst


def create_data_loaders(train_dst, val_dst, opts, distributed=False, rank=0):
    """Create data loaders with optional distributed sampling"""

    # Adjust batch size for ablation study
    batch_size = opts.batch_size
    if opts.ablation_study == "batch_size":
        ablation_params = (
            json.loads(opts.ablation_params) if opts.ablation_params else {}
        )
        batch_size = ablation_params.get("batch_size", opts.batch_size)

    if distributed:
        train_sampler = DistributedSampler(train_dst, shuffle=True)
        val_sampler = DistributedSampler(val_dst, shuffle=False)

        train_loader = data.DataLoader(
            train_dst,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = data.DataLoader(
            val_dst,
            batch_size=opts.val_batch_size,
            sampler=val_sampler,
            num_workers=2,
            pin_memory=True,
        )
    else:
        train_loader = data.DataLoader(
            train_dst,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            drop_last=True,
        )
        val_loader = data.DataLoader(
            val_dst, batch_size=opts.val_batch_size, shuffle=False, num_workers=2
        )

    return train_loader, val_loader


def validate(opts, model, loader, device, metrics, distributed=False, rank=0):
    """Validation function with distributed support"""
    metrics.reset()

    with torch.no_grad():
        for i, (images, labels) in tqdm(
            enumerate(loader), desc="Validating", disable=(distributed and rank != 0)
        ):
            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            outputs = model(images)
            preds = outputs.detach().max(dim=1)[1].cpu().numpy()
            targets = labels.cpu().numpy()

            metrics.update(targets, preds)

    score = metrics.get_results()

    # Aggregate metrics across all processes in distributed training
    if distributed:
        # Convert metrics to tensors and all_reduce
        score_tensor = torch.tensor(list(score.values()), device=device)
        dist.all_reduce(score_tensor, op=dist.ReduceOp.SUM)
        score_tensor /= dist.get_world_size()

        # Convert back to dict
        score_keys = list(score.keys())
        score = {key: float(score_tensor[i]) for i, key in enumerate(score_keys)}

    return score


def train_single_fold_distributed(
    rank, world_size, opts, fold_idx, train_indices, val_indices=None, logger=None
):
    """Train a single fold with distributed support"""

    # Setup distributed training
    if opts.distributed:
        setup_distributed(rank, world_size, opts.dist_url, opts.dist_backend)
        device = torch.device(f"cuda:{rank}")
    else:
        # Setup regular multi-GPU
        gpu_ids = [int(x) for x in opts.gpu_ids.split(",")]
        os.environ["CUDA_VISIBLE_DEVICES"] = opts.gpu_ids
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Only print on main process
    is_main_process = not opts.distributed or rank == 0

    if is_main_process:
        print(f"\n=== Training Fold {fold_idx + 1}/{opts.cv_folds} ===")
        print(f"Device: {device}")
        if opts.distributed:
            print(f"Distributed training on {world_size} GPUs")
        else:
            print(f"DataParallel training on GPUs: {opts.gpu_ids}")

    # Setup random seed
    torch.manual_seed(opts.random_seed + fold_idx + rank)
    np.random.seed(opts.random_seed + fold_idx + rank)
    random.seed(opts.random_seed + fold_idx + rank)

    # Setup dataset and data loaders
    train_dst, val_dst = get_dataset_with_indices(
        opts, train_indices, opts.distributed, rank
    )
    train_loader, val_loader = create_data_loaders(
        train_dst, val_dst, opts, opts.distributed, rank
    )

    if is_main_process:
        print(
            f"Fold {fold_idx + 1} - Train set: {len(train_dst)}, Val set: {len(val_dst)}"
        )

    # Setup model
    model = network.modeling.deeplabv3plus_mobilenet(
        num_classes=opts.num_classes, output_stride=opts.output_stride
    )

    if opts.separable_conv:
        network.convert_to_separable_conv(model.classifier)
    utils.set_bn_momentum(model.backbone, momentum=0.01)

    model.to(device)

    # Wrap model for multi-GPU training
    if opts.distributed:
        model = DDP(
            model, device_ids=[rank], output_device=rank, find_unused_parameters=True
        )
    else:
        model = nn.DataParallel(model)

    # Setup metrics, optimizer, scheduler, criterion
    metrics = StreamSegMetrics(opts.num_classes)

    # Setup optimizer with ablation study support
    lr = opts.lr
    if opts.ablation_study == "learning_rate":
        ablation_params = (
            json.loads(opts.ablation_params) if opts.ablation_params else {}
        )
        lr = ablation_params.get("lr", opts.lr)

    # Get the actual model for parameter access
    actual_model = model.module if hasattr(model, "module") else model

    optimizer = torch.optim.SGD(
        params=[
            {"params": actual_model.backbone.parameters(), "lr": 0.1 * lr},
            {"params": actual_model.classifier.parameters(), "lr": lr},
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

    # Setup criterion
    loss_type = opts.loss_type
    if opts.ablation_study == "loss_function":
        ablation_params = (
            json.loads(opts.ablation_params) if opts.ablation_params else {}
        )
        loss_type = ablation_params.get("loss_type", opts.loss_type)

    if loss_type == "focal_loss":
        criterion = utils.FocalLoss(ignore_index=255, size_average=True)
    elif loss_type == "cross_entropy":
        criterion = nn.CrossEntropyLoss(ignore_index=255, reduction="mean")

    # Create checkpoint directory (only on main process)
    if is_main_process:
        utils.mkdir("checkpoints")

    # Training loop
    best_score = 0.0
    cur_itrs = 0
    interval_loss = 0

    model.train()
    while cur_itrs < opts.total_itrs:
        # Set epoch for distributed sampler
        if opts.distributed and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(cur_itrs // len(train_loader))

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

            # Log metrics (only on main process)
            if is_main_process and logger is not None:
                current_lr = optimizer.param_groups[0]["lr"]
                logger.log_metrics(
                    cur_itrs,
                    {"loss": np_loss, "learning_rate": current_lr},
                    fold=fold_idx,
                )

            if is_main_process and cur_itrs % opts.print_interval == 0:
                interval_loss = interval_loss / opts.print_interval
                print(
                    f"Fold {fold_idx + 1}, Itrs {cur_itrs}/{opts.total_itrs}, Loss={interval_loss:.6f}"
                )
                interval_loss = 0.0

            if cur_itrs % opts.val_interval == 0:
                if is_main_process:
                    print("Validation...")

                model.eval()
                val_score = validate(
                    opts, model, val_loader, device, metrics, opts.distributed, rank
                )

                if is_main_process:
                    print(metrics.to_str(val_score))

                    # Log validation metrics
                    if logger is not None:
                        logger.log_metrics(
                            cur_itrs,
                            {
                                "val_miou": val_score["Mean IoU"],
                                "val_acc": val_score["Overall Acc"],
                            },
                            fold=fold_idx,
                        )

                    # Save best model
                    if val_score["Mean IoU"] > best_score:
                        best_score = val_score["Mean IoU"]

                        # Get state dict from the actual model
                        model_state = actual_model.state_dict()

                        torch.save(
                            {
                                "fold": fold_idx,
                                "cur_itrs": cur_itrs,
                                "model_state": model_state,
                                "optimizer_state": optimizer.state_dict(),
                                "scheduler_state": scheduler.state_dict(),
                                "best_score": best_score,
                                "val_score": val_score,
                            },
                            f"checkpoints/best_fold_{fold_idx}.pth",
                        )

                model.train()

            scheduler.step()

            if cur_itrs >= opts.total_itrs:
                break

    # Cleanup distributed training
    if opts.distributed:
        cleanup_distributed()

    return best_score, val_score if is_main_process else (0, {})


def main_worker(rank, world_size, opts):
    """Main worker function for distributed training"""

    # Set number of classes based on dataset
    if opts.dataset.lower() == "voc":
        opts.num_classes = 21
    elif opts.dataset.lower() == "cityscapes":
        opts.num_classes = 19

    is_main_process = not opts.distributed or rank == 0

    if is_main_process:
        print("=" * 50)
        print("Enhanced Multi-GPU Semantic Segmentation Training")
        print("=" * 50)
        print(f"Dataset: {opts.dataset}")
        print(f"Model: {opts.model}")
        print(f"Cross Validation Folds: {opts.cv_folds}")
        if opts.distributed:
            print(f"Distributed Training: {world_size} GPUs")
        else:
            print(f"DataParallel Training: GPUs {opts.gpu_ids}")
        if opts.ablation_study:
            print(f"Ablation Study: {opts.ablation_study}")
        print("=" * 50)

    # Create experiment logger (only on main process)
    logger = None
    if is_main_process:
        logger = create_experiment_logger(opts, "multi_gpu_cross_validation")

    # Cross validation setup
    if opts.dataset == "cityscapes":
        full_train_dst, _ = get_dataset_with_indices(opts)
    else:
        # For VOC or other datasets
        full_train_dst, _ = get_dataset_with_indices(opts)

    dataset_size = len(full_train_dst)
    indices = list(range(dataset_size))

    fold_results = []

    if opts.cv_folds == 1:
        # Single fold training
        if is_main_process:
            print("Single fold training (no cross validation)")

        start_time = time.time()
        best_score, val_score = train_single_fold_distributed(
            rank, world_size, opts, 0, indices, None, logger
        )
        fold_time = time.time() - start_time

        if is_main_process:
            fold_result = {
                "fold": 0,
                "best_miou": best_score,
                "final_scores": val_score,
                "training_time": fold_time,
            }
            fold_results.append(fold_result)
            logger.log_fold_result(0, fold_result)
            print(
                f"Training completed - Best mIoU: {best_score:.4f}, Time: {fold_time:.2f}s"
            )
    else:
        # Cross validation
        kfold = KFold(
            n_splits=opts.cv_folds, shuffle=True, random_state=opts.random_seed
        )

        for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(indices)):
            if opts.current_fold is not None and fold_idx != opts.current_fold:
                continue

            start_time = time.time()
            best_score, val_score = train_single_fold_distributed(
                rank, world_size, opts, fold_idx, train_indices, val_indices, logger
            )
            fold_time = time.time() - start_time

            if is_main_process:
                fold_result = {
                    "fold": fold_idx,
                    "best_miou": best_score,
                    "final_scores": val_score,
                    "training_time": fold_time,
                }
                fold_results.append(fold_result)
                logger.log_fold_result(fold_idx, fold_result)
                print(
                    f"Fold {fold_idx + 1} completed - Best mIoU: {best_score:.4f}, Time: {fold_time:.2f}s"
                )

    # Generate final results (only on main process)
    if is_main_process and opts.current_fold is None:
        cv_results = {
            "folds": fold_results,
            "mean_miou": np.mean([r["best_miou"] for r in fold_results]),
            "std_miou": np.std([r["best_miou"] for r in fold_results]),
            "ablation_study": opts.ablation_study,
            "distributed_training": opts.distributed,
            "gpu_count": world_size
            if opts.distributed
            else len(opts.gpu_ids.split(",")),
            "opts": vars(opts),
        }

        results_file = f"cv_results_multigpu_{opts.ablation_study or 'baseline'}.json"
        with open(results_file, "w") as f:
            json.dump(cv_results, f, indent=2)

        print("\nMulti-GPU Cross Validation Results:")
        print(
            f"Mean mIoU: {cv_results['mean_miou']:.4f} ± {cv_results['std_miou']:.4f}"
        )
        print(f"Results saved to {results_file}")

        # Generate visualizations and report
        logger.plot_training_curves()
        logger.plot_cross_validation_results()
        logger.generate_experiment_report()
        logger.save_final_results()


def main():
    opts = get_argparser().parse_args()

    if opts.distributed:
        # Distributed training
        world_size = len(opts.gpu_ids.split(","))
        opts.world_size = world_size

        # Spawn processes for distributed training
        mp.spawn(main_worker, nprocs=world_size, args=(world_size, opts), join=True)
    else:
        # Single process multi-GPU training
        main_worker(0, 1, opts)


if __name__ == "__main__":
    main()
