'''
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import CellposeDataset, get_transform
from utils_copy import _loss_fn_seg  # Cellpose-style loss function
from cellpose.models import CellposeModel

def build_lbl_np(targets):
    """
    Build a numpy array of shape (B, 3, H, W) for the ground truth, matching what _loss_fn_seg expects:
      - lbl[:, 0] = cellprob (binary)
      - lbl[:, 1] = flowY
      - lbl[:, 2] = flowX
    """
    all_lbl = []
    for t in targets:
        cellprob = (t["mask"] > 0.5).cpu().numpy().astype("float32")
        flows_np = t["flows"].cpu().numpy().astype("float32")
        flowY = flows_np[0]
        flowX = flows_np[1]
        stacked = np.stack([cellprob, flowY, flowX], axis=0)
        all_lbl.append(stacked)
    return np.stack(all_lbl, axis=0)

class RealCellposeWrapper(nn.Module):
    def __init__(self, pretrained_model=None, model_type='cyto', gpu=True, nchan=2):
        super().__init__()
        # Use nchan=2 to match the pretrained checkpoint
        cp_model = CellposeModel(
            gpu=gpu,
            model_type=model_type,
            pretrained_model=pretrained_model,
            nchan=nchan
        )
        self.net = cp_model.net

    def forward(self, x):
        out = self.net(x)
        if isinstance(out, tuple):
            seg = out[0]
        else:
            seg = out
        return seg


def train():
    # ----------------------------------------------------------------
    # 1) Setup file paths and hyperparameters
    # ----------------------------------------------------------------
    train_image_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/train/000.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/train/054.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033.tif",
    ]
    train_mask_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/train/000_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/054_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033_seg.npy",
    ]
    val_image_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/test/000.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/test/054.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/test/033.tif",
    ]
    val_mask_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/test/000_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/test/054_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/test/033_seg.npy",
    ]

    batch_size = 1
    num_epochs = 5
    learning_rate = 1e-3

    # ----------------------------------------------------------------
    # 2) Create Datasets & DataLoaders
    # ----------------------------------------------------------------
    train_dataset = CellposeDataset(
        image_paths=train_image_paths,
        mask_paths=train_mask_paths,
        transforms=None  # or get_transform(train=True)
    )
    val_dataset = CellposeDataset(
        image_paths=val_image_paths,
        mask_paths=val_mask_paths,
        transforms=None  # or get_transform(train=False)
    )

    def collate_fn(batch):
        return tuple(zip(*batch))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    # ----------------------------------------------------------------
    # 3) Initialize the RealCellposeWrapper and optimizer
    # ----------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RealCellposeWrapper(pretrained_model=None, model_type="cyto", gpu=(device.type=="cuda"), nchan=2).to(device)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    # ----------------------------------------------------------------
    # 4) Training loop
    # ----------------------------------------------------------------
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for images, targets in train_loader:
            imgs_tensor = torch.stack(images).to(device)  # Expected shape: (B, 3, H, W)
            preds = model(imgs_tensor)  # Forward pass through the real model
            
            lbl_np = build_lbl_np(targets)  # Build ground truth label array
            loss = _loss_fn_seg(lbl_np, preds, device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}")

        # Validation loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images_val, targets_val in val_loader:
                imgs_val_tensor = torch.stack(images_val).to(device)
                preds_val = model(imgs_val_tensor)
                lbl_val_np = build_lbl_np(targets_val)
                loss_val = _loss_fn_seg(lbl_val_np, preds_val, device)
                val_loss += loss_val.item()
        avg_val_loss = val_loss / len(val_loader)
        print(f"    Validation Loss: {avg_val_loss:.4f}")

    print("Training complete!")

if __name__ == "__main__":
    train()
'''




# train_new.py

import os
import time
import logging
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from utils import collate_fn
import matplotlib
# Non-interactive backend so we can save plots over SSH
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# Import your dataset definitions
from dataset import CellposeDataset, get_transform
# If your dataset.py is in the same directory, the above import works directly.
# Otherwise, adjust the path accordingly.

from cellpose import models
from cellpose import transforms as ctransforms

###############################################################################
# Logging Setup
###############################################################################
train_logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)


###############################################################################
# Example Loss Function
###############################################################################
def _loss_fn_seg(lbl, y, device):
    """
    Calculates the loss function between true labels lbl and prediction y.

    lbl: shape (B, 3, H, W) => [0]=cellprob, [1]=flowY, [2]=flowX
    y:   shape (B, 3, H, W) => we expect [0]=flowY, [1]=flowX, [2]=cellprob

    We'll do MSE on the flows, BCEWithLogits on the cellprob.
    """
    criterion = nn.MSELoss(reduction="mean")
    criterion2 = nn.BCEWithLogitsLoss(reduction="mean")

    # flows in lbl[:, 1:] => shape (B, 2, H, W)
    flows_target = 5.0 * torch.from_numpy(lbl[:, 1:]).to(device)
    flows_pred = y[:, :2]  # predicted flowY, flowX
    loss_flows = criterion(flows_pred, flows_target) / 2.0

    # cellprob in lbl[:, 0]
    cellprob_target = (torch.from_numpy(lbl[:, 0]) > 0.5).float().to(device)
    cellprob_pred = y[:, 2]  # predicted cellprob is channel 2
    loss_cellprob = criterion2(cellprob_pred, cellprob_target)

    return loss_flows + loss_cellprob


###############################################################################
# Helper to Build Ground Truth from the Dataset Targets
###############################################################################
def build_lbl_np(batch_targets):
    """
    batch_targets is a list of length B, each entry is a dict with:
        target["mask"] => shape (H, W)
        target["flows"] => shape (3, H, W) => [flowY, flowX, ???]
    
    We'll produce a NumPy array of shape (B, 3, H, W):
      [0]=cellprob, [1]=flowY, [2]=flowX
    """
    all_lbl = []
    for t in batch_targets:
        mask = t["mask"]  # shape (H, W), type Torch tensor
        flows = t["flows"]  # shape (3, H, W), Torch tensor

        mask_np = (mask > 0.5).astype(np.float32)
        flows_np = flows.astype(np.float32)

        flowY = flows_np[0]
        flowX = flows_np[1]
        stacked = np.stack([mask_np, flowY, flowX], axis=0)
        all_lbl.append(stacked)

    return np.stack(all_lbl, axis=0)  # shape => (B, 3, H, W)


###############################################################################
# Function to Save Sample Images from the DataLoader
###############################################################################
def save_sample_images(dataloader, output_dir="sample_outputs", max_samples=2):
    """
    Iterates over a few batches in the given dataloader, 
    saves each image+mask+flows as a single figure (PNG) to output_dir.

    max_samples: how many samples to save in total (not number of batches)
    """
    os.makedirs(output_dir, exist_ok=True)
    sample_count = 0

    for i, (images, targets) in enumerate(dataloader):
        # 'images' is a list of Tensors (shape (C,H,W))
        # 'targets' is a list of dicts: {"mask": mask_tensor, "flows": flows_tensor}
        # We'll process each item in the batch
        batch_size = len(images)

        for b in range(batch_size):
            image = images[b]   # shape: (C, H, W)
            target = targets[b] # dict with e.g. {"mask":..., "flows":...}

            # Convert image to NumPy for plotting => (H, W, C)
            img_np = image.permute(1, 2, 0).cpu().numpy()

            # Extract mask and flows from the target
            mask_tensor = target["mask"]  # shape (H, W)
            flows_tensor = target["flows"] # shape (3, H, W)

            # Convert these to NumPy
            mask_np = mask_tensor
            flows_np = flows_tensor  # shape (3, H, W)

            # Create a figure with 5 columns (image, mask, flows[0], flows[1], flows[2])
            plt.figure(figsize=(15, 3))

            # 1) Plot the image
            plt.subplot(1, 5, 1)
            plt.imshow(img_np)
            plt.title("Image")
            plt.axis("off")

            # 2) Plot the mask
            plt.subplot(1, 5, 2)
            if mask_np.ndim == 3 and mask_np.shape[0] == 1:
                plt.imshow(mask_np[0], cmap="gray")
            else:
                plt.imshow(mask_np, cmap="gray")
            plt.title("Mask")
            plt.axis("off")

            # 3,4,5) Plot each flow channel
            for flow_idx in range(flows_np.shape[0]):
                plt.subplot(1, 5, 3 + flow_idx)
                plt.imshow(flows_np[flow_idx], cmap="gray")
                plt.title(f"Flow {flow_idx}")
                plt.axis("off")

            save_path = os.path.join(output_dir, f"sample_{sample_count}.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved sample {sample_count} to {save_path}")

            sample_count += 1
            if sample_count >= max_samples:
                return  # stop after max_samples


def get_lr_scheduler(
    optimizer: optim.Optimizer,
    epochs: int
) -> SequentialLR:
    """Creates a cosine annealing scheduler with linear warmup.

    The warm up period is the first 10 epochs, or less if the total
    number of epochs is less than 10. The epochs past 10 are the
    cosine annealing period.

    Args:
        optimizer (optim.Optimizer): The optimizer to use.
        epochs (int): The number of epochs to train for. Must be\
            greater than 0, but values larger than 10 are recommended.

    Returns:
        SequentialLR: The scheduler.
    """
    warmup_scheduler = LinearLR(optimizer, start_factor=0.05, total_iters=min(10, epochs))
    if epochs <= 10:
        return warmup_scheduler

    main_scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs - 10, 0))
    scheduler = SequentialLR(optimizer, [warmup_scheduler, main_scheduler], milestones=[10])

    return scheduler


###############################################################################
# The Core Training Loop
###############################################################################
def train_pipeline(
    train_image_paths,
    train_mask_paths,
    val_image_paths,
    val_mask_paths,
    pretrained_model=None,
    nchan=3,
    n_epochs=10,
    batch_size=2,
    learning_rate=1e-3,
    device=None,
    resize=(256, 256),
    normalize=True,
    save_path=None
):
    """
    Train a Cellpose-based model using your CellposeDataset.
    - train_image_paths, train_mask_paths: lists of training images and .npy mask data
    - val_image_paths, val_mask_paths: lists of validation images and .npy mask data
    - model_type: typically 'cyto' or 'nuclei' or 'cyto2'
    - pretrained_model: path or None
    - nchan: number of channels (3 for RGB)
    - n_epochs, batch_size, learning_rate: training hyperparams
    - resize: e.g. (256, 256) to keep input shapes consistent
    - device: 'cuda' or 'cpu'
    - save_path: if provided, saves final model to this path.
    """

    # 1) Setup device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    train_logger.info(f"Using device: {device}")

    # 2) Create the training & validation datasets
    #    get_transform(train=True/False) can be used if you want augmentations.
    train_dataset = CellposeDataset(
        image_paths=train_image_paths,
        mask_paths=train_mask_paths,
        resize=resize
        # transforms=get_transform(train=True),  # or None if you prefer
        # normalize=normalize
    )
    val_dataset = CellposeDataset(
        image_paths=val_image_paths,
        mask_paths=val_mask_paths,
        resize=resize
        # TODO: for now i have set these to not be used, i will use these in future
        # transforms=get_transform(train=False), # or None
        # normalize=normalize
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    # just to verify that data loading is correct.
    save_sample_images(train_loader, output_dir="train_samples", max_samples=4)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    # 4) Build the Cellpose model
    #    We'll get its internal torch net for direct training.
    cp_model = models.CellposeModel(
        gpu=(device.type == "cuda"),
        pretrained_model=pretrained_model,
        nchan=nchan
    )
    net = cp_model.net.to(device)

    # 5) Setup an optimizer
    # optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-5) # was using this just coz
    optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9)
    schedular = get_lr_scheduler(optimizer=optimizer, epochs=n_epochs)

    # 6) Training Loop
    train_logger.info("Starting training ...")
    start_time = time.time()

    for epoch in range(n_epochs):
        net.train()
        epoch_loss = 0.0

        for images, targets in train_loader:
            # images: list of length B, each is a torch Tensor shape (C,H,W)
            # targets: list of length B, each is a dict{"mask":..., "flows":...}

            # Build a single Tensor for images => shape (B, C, H, W)
            # each 'images[i]' is a 3D Tensor => (C,H,W), so stack them
            batch_imgs = torch.stack(images, dim=0).to(device)

            # Forward pass => net returns e.g. (prediction, styles) or just a single Tensor
            # Typically the net returns a tuple, so let's do:
            preds_tuple = net(batch_imgs)  # Could be a tuple
            if isinstance(preds_tuple, tuple):
                preds = preds_tuple[0]  # shape => (B, 3, H, W)
            else:
                preds = preds_tuple

            # Now build the ground-truth label array for the flows + cellprob
            lbl_np = build_lbl_np(targets)

            # Compute loss
            loss = _loss_fn_seg(lbl_np, preds, device)

            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedular.step()

            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        train_logger.info(f"Epoch [{epoch+1}/{n_epochs}] => Train Loss: {epoch_loss:.4f}")

        # Optionally do a quick validation pass (omitted for brevity)
        # We'll skip it here, since you said you have a separate file for evaluation.

    total_time = time.time() - start_time
    train_logger.info(f"Training completed in {total_time/60:.2f} min")

    # 7) Save final model if requested
    if save_path is not None:
        # The underlying net can be saved with net.save_model(...) or the entire cp_model
        final_model_path = os.path.join(save_path, "cellpose_3ch_final.pth")
        net.save_model(final_model_path)
        train_logger.info(f"Saved final model to {final_model_path}")

    return cp_model  # or net, whichever you prefer


###############################################################################
# Example Main
###############################################################################
def main():
    # Example usage
    train_logger.setLevel(logging.DEBUG)

    train_image_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/train/000.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/train/054.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033.tif",
    ]
    train_mask_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/train/000_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/054_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033_seg.npy",
    ]
    val_image_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/test/000.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/test/054.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/test/033.tif",
    ]
    val_mask_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/test/000_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/test/054_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/test/033_seg.npy",
    ]

    # 2) Basic hyperparams
    n_epochs = 5
    batch_size = 2
    lr = 1e-3
    resize_dims = (256, 256)

    # 3) Launch the training pipeline
    _ = train_pipeline(
        train_image_paths=train_image_paths,
        train_mask_paths=train_mask_paths,
        val_image_paths=val_image_paths,
        val_mask_paths=val_mask_paths,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=lr,
        resize=resize_dims,
        normalize=True,
        nchan=3,  # we want 3-channel input
        save_path="/home/adrit/home/paracell/paracell/segmentation"
    )


if __name__ == "__main__":
    main()
