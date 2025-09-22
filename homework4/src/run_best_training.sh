#!/bin/bash

# Script to run best training for Cityscapes

# Ensure the script exits if any command fails
set -e

# --- Configuration ---
# Absolute path to your Cityscapes dataset
CITYSCAPES_ROOT="/pasteur/u/yiming/homework4/cityscapes"

# Path to your main MMSegmentation configuration file
CONFIG_FILE="configs/cityscapes/model_best.py"

# Number of GPUs (as in your original command)
GPUS=6

# Workspace root (where dist_train.sh is located, assuming this script is in segmentation/)
WORKSPACE_ROOT=$(pwd) # This script should be in the segmentation directory

WORK_DIR="work_dirs/cityscapes_best"

CFG_OPTIONS="\
data.train.data_root='${CITYSCAPES_ROOT}' \
data.train.data_root='${CITYSCAPES_ROOT}' \
data.train.img_dir='leftImg8bit/train/' \
data.train.ann_dir='gtFine/train/' \
data.val.data_root='${CITYSCAPES_ROOT}' \
data.val.img_dir='leftImg8bit/val/' \
data.val.ann_dir='gtFine/val/' \
data.test.data_root='${CITYSCAPES_ROOT}' \
data.test.img_dir='leftImg8bit/val/' \
data.test.ann_dir='gtFine/val/' \
work_dir='${WORK_DIR}'"

TRAIN_CMD="bash ./dist_train.sh ${CONFIG_FILE} ${GPUS} --cfg-options ${CFG_OPTIONS}"

echo "Training command:"
echo "${TRAIN_CMD}"
echo "Output will be in: ${WORK_DIR}"

eval ${TRAIN_CMD}

echo "----------------------------------------------------"
echo "Finished Training"
echo "----------------------------------------------------"

