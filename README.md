# SFB-YOLOv8
 SFB-YOLOv8 object detection model.
## Download

The complete SFB-YOLOv8 project, including the modified Ultralytics 8.3.240 source code, model configuration files, training and evaluation scripts, and datasets, is available for download below.

**[Download Ultralytics8.3.240.rar (1.7 GB)](https://github.com/caoyiming63/SFB-YOLOv8/releases/download/V1.0/Ultralytics8.3.240.rar)**

After downloading, extract the archive and follow the instructions below.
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
## 7. Measuring Inference Speed on the NVIDIA Jetson Orin Nano Super

The following steps use SFB-YOLOv8 as an example. Both benchmarks measure forward inference at a batch size of 1 and an input resolution of 640 × 640. They exclude image preprocessing and postprocessing.

### 7.1 Export the PyTorch checkpoint to ONNX

Copy the modified Ultralytics workspace to the Jetson. Place a copy of the trained `best.pt` from Section 5 in the workspace root and rename it `SFB.pt`. In this example, the workspace is `~/Ultralytics8.3.240`. If your workspace is elsewhere, adjust the `cd` command below. Run all subsequent commands from that directory in the same Bash terminal.

```bash
cd ~/Ultralytics8.3.240
```

Create a Python file named `export.py` in the workspace root and paste the following code into it.

```python
from ultralytics import YOLO

model = YOLO("SFB.pt")

model.export(
    format="onnx",
    imgsz=640,
    batch=1,
    opset=17,
    simplify=True,
    dynamic=False
)

print("ONNX export finished")
```

Run the following command in the terminal to generate `SFB.onnx`.

```bash
python3 export.py
```

### 7.2 Build the TensorRT FP16 engine

Check the active power mode on the Jetson.

```bash
sudo nvpmodel -q
```

Verify that the device is in `MAXN_SUPER` mode before proceeding. Fix the CPU and GPU clock frequencies and build the TensorRT engine using the following commands.

```bash
sudo jetson_clocks

/usr/src/tensorrt/bin/trtexec \
  --onnx=SFB.onnx \
  --saveEngine=SFB_fp16.engine \
  --fp16 \
  --memPoolSize=workspace:2048 \
  --skipInference
```

The resulting `SFB_fp16.engine` file is saved in the workspace root. Keep the same power mode and clock settings for both benchmarks.

### 7.3 Measure inference speed in TensorRT FP16

Run the following command **five times** using the same engine. Each run includes a 2-second warm-up followed by at least 60 seconds of measurement. Host–device data transfers are disabled.

```bash
/usr/src/tensorrt/bin/trtexec \
  --loadEngine=SFB_fp16.engine \
  --warmUp=2000 \
  --duration=60 \
  --noDataTransfers \
  --useSpinWait
```

For each run, record the `mean` value in milliseconds on the `GPU Compute Time` line of the performance summary. At batch size 1, calculate the inference speed for each run as follows.

`FPS = 1000 / mean GPU compute time (ms)`

Report the arithmetic mean of the five FPS values.

### 7.4 Measure inference speed in PyTorch FP32

Copy the entire block below, including the first line and the final `PY`, into the Bash terminal and press Enter. No separate Python file is required.

```bash
python3 - <<'PY'
from ultralytics import YOLO
import torch
import numpy as np

WEIGHT = "SFB.pt"

WARMUP = 50
RUNS = 300
ROUNDS = 3

model = YOLO(WEIGHT)
net = model.model.cuda().eval().float()

# Fixed input shape, batch size 1, 640 × 640, FP32
x = torch.randn(
    1, 3, 640, 640,
    device="cuda",
    dtype=torch.float32
)

# Warm up once before the three timed rounds.
print("Warming up...")
with torch.no_grad():
    for _ in range(WARMUP):
        _ = net(x)

torch.cuda.synchronize()

round_means = []

for r in range(ROUNDS):
    times = []

    with torch.no_grad():
        for _ in range(RUNS):

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()

            _ = net(x)

            end.record()
            end.synchronize()

            times.append(start.elapsed_time(end))

    mean_ms = np.mean(times)
    std_ms = np.std(times)
    fps = 1000.0 / mean_ms

    round_means.append(mean_ms)

    print(
        f"Round {r+1}: "
        f"{mean_ms:.3f} ± {std_ms:.3f} ms/image, "
        f"{fps:.2f} FPS"
    )

final_ms = np.mean(round_means)
final_std = np.std(round_means)
final_fps = 1000.0 / final_ms

print("\n===== FINAL =====")
print(f"Latency: {final_ms:.3f} ± {final_std:.3f} ms/image")
print(f"FPS: {final_fps:.2f}")
PY
```

The script performs 50 warm-up passes once, followed by three rounds of 300 timed forward passes. It uses CUDA events to measure the latency of each pass and calculates the final FPS as 1,000 divided by the mean latency in milliseconds across all 900 timed passes. Record the `FPS` value under `FINAL` directly. The script has already performed the conversion.
