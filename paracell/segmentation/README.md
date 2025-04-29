# Paracell Cell Segmentation Project

This repository provides a training and evaluation pipeline for cell segmentation using Cellpose. It includes:

- **`dataset.py`**  
  Defines a custom `CellposeDataset` class for loading images, corresponding masks, and (optionally) flow fields. Includes functionality for random cropping, resizing, and other preprocessing steps.

- **`transforms.py`**  
  Contains data augmentation transforms (random rotation, random flipping) that operate on images and their associated flow fields.

- **`eval.py`**  
  Defines routines to evaluate a model’s performance using COCO-like metrics (average precision, average recall) by converting Cellpose-style masks into COCO annotation formats, and then running the standard COCO evaluation pipeline.

- **`engine.py`**  
  Implements the core training logic and ties together data loading, forward passes, backpropagation, scheduling, and logging. Also includes checkpoint evaluation and logging to TensorBoard.

- **`train.py`**  
  The main training entry point. Loads config settings, initializes the model and dataset, sets up the optimizer and schedulers, then runs the training loop and periodic model evaluation.

- **`utils.py`**  
  Provides helper functions, including the custom segmentation loss, utility to build label tensors from dataset outputs, simple learning-rate schedulers, file path utilities, and a function to save sample images/masks/flows.
  
## Dataset
### Directory structure
```
<data_dir>/
    <image_file_1>.tif
    <image_file_2>.tif
    ...
    <image_file_1>_seg.npy
    <image_file_2>_seg.npy
    ...
```
## Training
### Basic command-line
```
python train.py <path_to_config_file>
```
#### This will:
1. Create a CellposeDataset for training and validation.

2. Initialize the Cellpose model with custom transformations.

3. Run the training loop for the specified number of epochs.

4. Periodically evaluate on the validation set and log results.

5. Save checkpoints in the directory specified by your config.

6. During training, the pipeline automatically performs evaluation.

## Configuration File
The config file looks like:
```
paths:
  train_dir: "path/to/train/images"
  validation_dir: "path/to/val/images"
  model_save_path: "models/"
  image_suffix: ".tif"
  mask_suffix: "_seg.npy"
  
model:
  name: "cellpose3chan"
  cell_diameter: 30
  pretrained_model_path: "path/to/pretrained/model"

training:
  learning_rate: 0.1
  batch_size: 4
  n_epochs: 50
  normalize: true
  n_workers: 4
  save_every: 5
  eval_every: 5
  device: "cuda"
  early_stop: false
  early_stop_metric: "AP"
  early_stop_patience: 8
  early_stop_min_delta: 0.001


```

