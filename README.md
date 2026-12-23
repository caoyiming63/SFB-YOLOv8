# SFB-YOLOv8
 SFB-YOLOv8 object detection model.
## 1. Project Overview

To facilitate the reproduction of the experimental results reported
in our paper, we have made the complete experimental workspace based
on Ultralytics 8.3.240 publicly available at
https://github.com/caoyiming63/SFB-YOLOv8/.

The repository includes the source code of the proposed modules,
model configuration files, pre-split datasets, and training scripts.
Researchers can download the entire project to their local computers
and reproduce the experiments by following the instructions below.

## 2. Project Structure

The main files and directories are described below.

- `Ultralytics8.3.240/ultralytics/nn/modules/block.py`
  Contains the implementations of ShuffleNetv2-DynamicConv (S),
  C2f_Faster (F), and BiFPN (B) used in SFB-YOLOv8.

- `Ultralytics8.3.240/ultralytics/cfg/models/v8/SFB-YOLOv8.yaml`
  Defines the network architecture of SFB-YOLOv8.

- `Ultralytics8.3.240/datasets/`
  Contains the Laboro Tomato and TomatOD datasets with the same
  data partitions used in our experiments. No additional dataset
  downloading or repartitioning is required.

- `Ultralytics8.3.240/Laboro_Tomato.yaml`
  Dataset configuration file for Laboro Tomato.

- `Ultralytics8.3.240/TomatOD.yaml`
  Dataset configuration file for TomatOD.

- `Ultralytics8.3.240/train.py`
  Training script for the detection models.
## 3. Environment Setup

We used Miniconda to manage the Python environment. Section 3.1 (Table 3) of the paper lists the hardware and training settings.

Open **Anaconda Prompt (cmd.exe)** in the downloaded repository and enter the folder containing `train.py` and `pyproject.toml`. Run all subsequent commands from this folder.

```bat
cd Ultralytics8.3.240
```

Create the environment once. The following commands install the CUDA 12.6 build of PyTorch and the local version of Ultralytics that includes the SFB-YOLOv8 modules.

```bat
conda create -n ultralytics python=3.9.25 pip -y
conda activate ultralytics
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

To verify that PyTorch can access the GPU, run the following command. It should print `True`.

```bat
python -c "import torch; print(torch.cuda.is_available())"
```

## 4. Dataset Preparation

The training script uses `Laboro_Tomato.yaml` by default. Keep the supplied training, validation, and test folders under `datasets/LaboroTomato_split/` unchanged to reproduce the data split used in the paper.

## 5. Model Training

To train SFB-YOLOv8 on Laboro Tomato, activate the environment and run the training script.

```bat
conda activate ultralytics
python train.py
```

The first training run saves the best checkpoint to `runs/Laboro/SFB-YOLOv8/weights/best.pt`. For subsequent runs, use the checkpoint from the run directory shown in the terminal.

## 6. Inference on the Laboro Tomato Test Set

After training, run the following command in the same terminal to generate predictions for the test images.

```bat
yolo detect predict model=runs/Laboro/SFB-YOLOv8/weights/best.pt source=datasets/LaboroTomato_split/test/images save=True project="%CD%/runs/detect" name=predict
```

The annotated images are saved in `runs/detect/predict/` under `Ultralytics8.3.240/`. If that directory already exists, the run name receives a numeric suffix. The terminal displays the output path.

To compute precision, recall, mAP@50, and mAP@50–95 on the full test set, run this separate command.

```bat
yolo detect val model=runs/Laboro/SFB-YOLOv8/weights/best.pt data=Laboro_Tomato.yaml split=test
```
