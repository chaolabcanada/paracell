import os
import torch
from torch.utils.data import DataLoader

from dataset import CellposeDataset, get_transform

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
        "/mnt/RSX/cellpose_3ch/Dataset/train/100.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033.tif",
    ]
    train_mask_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/train/000_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/100_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033_seg.npy",
    ]

    # If you have a separate validation/test set:
    val_image_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/test/000.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/test/100.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/test/033.tif",
    ]
    val_mask_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/test/000_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/test/100_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/test/033_seg.npy",
    ]

    batch_size = 1
    num_workers = 4  # Adjust for your system
    resize_dims = (256, 256)  # (width, height)
    normalize = True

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


if __name__ == "__main__":
    main()
