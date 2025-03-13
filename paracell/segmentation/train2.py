import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from paracell.segmentation.dataset import CellposeDataset
from cellpose.train import _loss_fn_seg  # <-- We'll use this for the Cellpose-style loss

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
    

def collate_fn(batch):
    """
    Because our dataset returns (image, target), this collate_fn
    will group all images into one list, and all targets into another list.
    """
    return tuple(zip(*batch))


class CellposeLikeNet(nn.Module):
    """
    Example network producing (flowY, flowX, cellprob) at the output channels.
    You can replace this with your actual Cellpose net or custom net.
    """
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        # x: shape (B, 3, H, W)
        # returns shape (B, out_channels, H, W), 
        # ideally [0] = flowY, [1] = flowX, [2] = cellprob
        return self.net(x)


def build_lbl_np(targets):
    """
    Builds a NumPy array of shape (B, 3, H, W) for the ground truth,
    matching what _loss_fn_seg expects:
      - lbl[b, 0] = cellprob
      - lbl[b, 1] = flowY
      - lbl[b, 2] = flowX

    Since your dataset returns:
      target["mask"] : shape (H, W)
      target["flows"]: shape (3, H, W) => presumably [flowY, flowX, ...?]
      or your dataset might store them differently.

    Adjust if your flows array has a different ordering.
    """
    all_lbl = []
    for t in targets:
        # Convert the single-channel mask to binary cellprob
        #   shape => (H, W)
        cellprob = (t["mask"] > 0.5).astype("float32")

        # flows => shape (3, H, W)
        # We'll assume flows[0] = flowY, flows[1] = flowX, flows[2] = ??? 
        # If your third channel is actually cellprob, adjust accordingly,
        # but typically your dataset has separate "mask" + "flows".
        flows_np = t["flows"].astype("float32")

        # We'll stack: [0]=cellprob, [1]=flowY, [2]=flowX
        flowY = flows_np[0]
        flowX = flows_np[1]

        stacked = np.stack([cellprob, flowY, flowX], axis=0)  # shape (3, H, W)
        all_lbl.append(stacked)

    # shape => (B, 3, H, W)
    return np.stack(all_lbl, axis=0)


def main():
    # ----------------------------------------------------------------
    # 1) Setup file paths, hyperparameters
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
    num_workers = 4
    resize_dims = (256, 256)
    normalize = True
    learning_rate = 1e-3
    num_epochs = 5

    # ----------------------------------------------------------------
    # 2) Create Datasets & DataLoaders (no transforms for now)
    # ----------------------------------------------------------------
    train_dataset = CellposeDataset(
        image_paths=train_image_paths,
        mask_paths=train_mask_paths
        # transforms=get_transform(train=True),
        # resize=resize_dims,
        # normalize=normalize
    )

    val_dataset = CellposeDataset(
        image_paths=val_image_paths,
        mask_paths=val_mask_paths
        # transforms=get_transform(train=False),
        # resize=resize_dims,
        # normalize=normalize
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
        # num_workers=0  # set to 0 or 4 as you prefer
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
        # num_workers=0
    )

    # ----------------------------------------------------------------
    # 3) Create model, optimizer
    # ----------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Real cellpose net might produce flowY, flowX, cellprob => 3 channels out
    model = CellposeLikeNet(in_channels=3, out_channels=3).to(device)

    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    # We won't define `criterion = ...` because we have _loss_fn_seg from utils_copy
    # which combines MSE for flows + BCE for cellprob.

    # ----------------------------------------------------------------
    # 4) Training Loop
    # ----------------------------------------------------------------
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for batch_idx, (images, targets) in enumerate(train_loader):
            # images is a list of length B, each shape (C,H,W)
            # targets is a list of length B, each a dict {mask, flows,...}

            # 1) Move images to device, shape => (B,C,H,W)
            imgs_tensor = torch.stack(images, dim=0).to(device)

            # 2) Forward pass => net outputs (B,3,H,W)
            preds = model(imgs_tensor)

            # 3) Build the label in shape (B,3,H,W) as a NumPy array
            lbl_np = build_lbl_np(targets)

            # 4) Use the cellpose style loss
            loss = _loss_fn_seg(lbl_np, preds, device)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}")

        # ----------------------
        # 5) Validation Step
        # ----------------------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images_val, targets_val in val_loader:
                imgs_val_tensor = torch.stack(images_val, dim=0).to(device)
                preds_val = model(imgs_val_tensor)

                lbl_val_np = build_lbl_np(targets_val)
                loss_val = _loss_fn_seg(lbl_val_np, preds_val, device)
                val_loss += loss_val.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"    Validation Loss: {avg_val_loss:.4f}")

    print("Training complete!")


if __name__ == "__main__":
    main()
