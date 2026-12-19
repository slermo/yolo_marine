# YOLO Marine — Detection of Underwater Organisms

This repository contains the experiments from a master's thesis on balancing detection accuracy, inference latency and generalization across underwater environments.

The study compared four detectors and three levels of data augmentation on [The Brackish Dataset (AAU)](https://www.kaggle.com/datasets/aalborguniversity/brackish-dataset/). It then tested whether pretraining on Brackish improved detection after fine-tuning on **DUO**, a different underwater dataset.

## Key findings

- **Detector choice.** YOLOv8s, YOLO26s, YOLO26l and RT-DETR-L classified objects similarly well on Brackish, but inference latency varied by **3.8×**. The thesis reports **7.4 ms per image** for YOLOv8s and **28.1 ms** for RT-DETR-L. It recommends YOLOv8s for real-time use on limited hardware and YOLO26l when detection quality takes priority over latency.
- **Training on Brackish.** YOLOv8s localized objects most accurately with **weak augmentation**. Increasing augmentation strength reduced mAP@50–95 at each step, while precision and recall changed little.
- **Transfer from Brackish to DUO.** After fine-tuning on DUO, YOLOv8s achieved the highest test mAP@50–95 with **COCO initialization** (0.6743). Among the two models pretrained on Brackish, strong augmentation during pretraining transferred better than weak augmentation (0.6574 vs. 0.6525).

![YOLOv8s validation curves on Brackish: weak augmentation yields the highest mAP@50–95, while precision and recall converge to similar values across all three settings.](output/aug_overview.png)

*YOLOv8s validation metrics over 30 epochs on Brackish. Blue, orange and red show weak, medium and strong augmentation, respectively. [View the full-size chart](output/aug_overview.png).*

**Experiment notebooks:** [Brackish detector comparison](notebooks/compare_models.ipynb) · [YOLOv8s transfer to DUO](notebooks/compare_duo_transfer.ipynb)

The detector comparison notebook shows a separate benchmark run, so its timings differ from those reported in the thesis.

## Dataset: Brackish

6 classes: `fish`, `small_fish`, `crab`, `shrimp`, `jellyfish`, `starfish`

| Split | Frames | Objects |
| ----- | ------ | ------- |
| Train | 11 739 | 28 518  |
| Val   | 1 467  | 3 581   |
| Test  | 1 468  | 3 466   |

## Project Structure

```
yolo_marine/
├── configs/
│   ├── augmentations.yaml   # weak / medium / strong presets
│   ├── dataset.yaml         # dataset paths and class names
│   └── train_base.yaml      # shared training hyperparameters
├── src/
│   ├── prepare_dataset.py   # Brackish videos → YOLO format
│   ├── train.py             # training CLI
│   ├── evaluate.py          # test-set evaluation with per-class metrics
│   └── compare.py           # cross-model comparison charts
├── notebooks/               # EDA and results visualization
├── runs/                    # training artifacts (gitignored)
└── data/                    # dataset files (gitignored)
```

## Setup

Requires Python 3.10–3.12, CUDA 12.8+, PyTorch 2.7+.

```bash
# Install dependencies
poetry install

# Verify GPU
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

## Usage

### 1. Prepare dataset

```bash
python -c "import kagglehub; kagglehub.dataset_download('aalborguniversity/brackish-dataset')"
python -m src.prepare_dataset
```

### 2. Train

```bash
# Single experiment
python src/train.py --model yolo26s --aug weak

# All augmentation presets for a model
python src/train.py --model yolo26s --aug weak medium strong

# Reproduce YOLOv8s baseline
python src/train.py --model yolov8s --aug weak medium strong
```

Training parameters (shared, see `configs/train_base.yaml`):

- Epochs: 30, Image size: 640, Batch: 32, Patience: 10, Seed: 42

### 3. Evaluate

```bash
# Evaluate on test set (confusion matrix, per-class AP, speed)
python src/evaluate.py --model yolo26s --aug weak medium strong

# Both models at once
python src/evaluate.py --model yolov8s yolo26s --aug weak medium strong
```

### 4. Compare

```bash
# Generate comparison charts and summary table
python src/compare.py
```

Outputs saved to `runs/figures/`.

## Augmentation Presets

| Parameter | Weak  | Medium | Strong |
| --------- | ----- | ------ | ------ |
| fliplr    | 0.5   | 0.5    | 0.5    |
| hsv_h     | 0.014 | 0.05   | 0.1    |
| hsv_s     | 0.1   | 0.2    | 0.3    |
| hsv_v     | 0.1   | 0.2    | 0.3    |
| degrees   | 0     | 10     | 15     |
| translate | 0.0   | 0.05   | 0.1    |
| scale     | 0.0   | 0.15   | 0.3    |

## Hardware

Target: NVIDIA RTX 5060 Ti 16GB (Blackwell), CUDA 12.8, Windows
