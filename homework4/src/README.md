To run the code, you first need to download the Cityscapes dataset and create a virtual environment and install the dependencies.

You can use `uv` to create a virtual environment and install the dependencies.

```bash
uv venv --python 3.9
source .venv/bin/activate
uv pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113
uv pip install future tensorboard opencv-python openmim timm==0.6.11 mmdet==2.28.1 termcolor yacs pyyaml scipy numpy==1.26.4 pydantic==1.10.1 tomli platformdirs
mim install mmcv-full==1.5.0
mim install mmsegmentation==0.27.0
cd ./ops_dcnv3
sh ./make.sh
python test.py
uv pip install yapf==0.40.1
```

Then, you should split the dataset into 3 folds by running the following command:

```bash
cd segmentation
python prepare_cityscapes_folds.py /path/to/your/cityscapes
```

Then, you should change the root path in the `run_kfold_training.sh` script and run the training script by running the following command:

```bash
bash run_kfold_training.sh
```

The training process will be automatically managed by the script, and the results will be saved in the `work_dirs` directory.

After the training process is finished, you can use the following command to visualize the results:

```bash
CUDA_VISIBLE_DEVICES=0 python image_demo.py \
  /path/to/your/image.jpg \
  configs/cityscapes/model.py  \
  /path/to/your/model.pth  \
  --palette cityscapes
```

The result is saved in the `demo` directory.
