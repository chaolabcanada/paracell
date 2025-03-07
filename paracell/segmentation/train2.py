import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import CellposeDataset, get_transform


class DummyModel(nn.Module):
    """
    A placeholder model for demonstration.
    In practice, replace this with your Cellpose net or other architecture.
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # A trivial CNN block
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        # x: shape (B, 3, H, W)
        # returns shape (B, out_channels, H, W)
        return self.net(x)

def collate_fn(batch):
    """
    Because our dataset returns (image, target), this collate_fn
    will group all images into one list, and all targets into another list.
    """
    return tuple(zip(*batch))


def main():
    # We'll store text messages here and then save them to a file
    log_lines = []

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

    # If you have a separate validation/test set:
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
    num_workers = 4  # Adjust for your system
    resize_dims = (256, 256)  # (width, height)
    normalize = True
    learning_rate = 1e-3
    num_epochs = 5

    # Create Datasets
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

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
        # num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
        # num_workers=num_workers,
    )

    # -----------------------------------------------------
    # 3) Initialize Model, Optimizer, Loss
    # -----------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DummyModel(in_channels=3, out_channels=3).to(device)
    # out_channels=3 for demonstration (maybe flows + cellprob). 
    # Adjust as needed for real use.

    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    # For a segmentation-like dummy, let's do a simple MSE or cross-entropy
    criterion = nn.MSELoss()

    # -----------------------------------------------------
    # 4) Training Loop
    # -----------------------------------------------------
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for batch_idx, (images, targets) in enumerate(train_loader):
            # images: list of length B, each shape (C, H, W)
            # targets: list of length B, each a dict with "mask" and "flows"

            # Move everything to device
            # Usually you'd stack images into a single tensor: shape (B, C, H, W)
            imgs_tensor = torch.stack(images, dim=0).to(device)  # (B, C, H, W)
            # We won't actually use flows in our dummy example, so let's do a dummy mask
            masks_tensor = torch.stack([t["mask"] for t in targets], dim=0).float().to(device)
            # shape => (B, H, W). For MSE with model output shape (B, 3, H, W),
            # we might expand dims or do something else. 
            # Let's unsqueeze a channel dimension so that the mask is (B, 1, H, W).
            masks_tensor = masks_tensor.unsqueeze(1)

            # Forward pass
            preds = model(imgs_tensor)  # (B, 3, H, W) in our dummy model

            # For MSE, we need preds and targets of the same shape
            # We'll just slice preds to shape (B,1,H,W) to match masks_tensor:
            preds_mask = preds[:, :1, :, :]  # just take first channel
            loss = criterion(preds_mask, masks_tensor)

            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}")

        # -----------------------------------------------------
        # 5) Validation Step (Optional)
        # -----------------------------------------------------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images_val, targets_val in val_loader:
                imgs_val_tensor = torch.stack(images_val, dim=0).to(device)
                masks_val_tensor = torch.stack([t["mask"] for t in targets_val], dim=0).float().to(device)
                masks_val_tensor = masks_val_tensor.unsqueeze(1)

                preds_val = model(imgs_val_tensor)
                preds_val_mask = preds_val[:, :1, :, :]
                loss_val = criterion(preds_val_mask, masks_val_tensor)
                val_loss += loss_val.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"    Validation Loss: {avg_val_loss:.4f}")

    print("Training complete!")


'''
    # Debug info
    log_lines.append("=== Checking one batch from the training loader ===")
    train_batch = next(iter(train_loader))
    images, targets = train_batch

    log_lines.append(f"Number of images in batch: {len(images)}")
    log_lines.append(f"Shape of first image: {images[0].shape}")
    log_lines.append(f"Type of first target: {type(targets[0])}")
    if isinstance(targets[0], dict):
        log_lines.append(f"Target keys: {targets[0].keys()}")

    log_lines.append("\n=== Checking one batch from the validation loader ===")
    val_batch = next(iter(val_loader))
    images_val, targets_val = val_batch
    log_lines.append(f"Number of images in val batch: {len(images_val)}")
    log_lines.append(f"Shape of first val image: {images_val[0].shape}")
    if isinstance(targets_val[0], dict):
        log_lines.append(f"Target val keys: {targets_val[0].keys()}")

    log_lines.append("\nData loading test complete!")

    # Save log to file
    output_log_path = "train2_log.txt"
    with open(output_log_path, "w") as f:
        for line in log_lines:
            f.write(line + "\n")

    print(f"Log saved to {output_log_path}")
    '''


if __name__ == "__main__":
    main()
