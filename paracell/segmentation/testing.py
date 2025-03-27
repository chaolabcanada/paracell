import os
import matplotlib
# Non-interactive backend so we can save plots over SSH
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from dataset import CellposeDataset  # Make sure this dataset returns (image, target)

def collate_fn(batch):
    """
    Because our dataset returns (image, target), this collate_fn
    will group all images into one list, and all targets into another list.
    """
    return tuple(zip(*batch))

def test_dataset_and_save(dataset, output_dir="test_output"):
    """
    Creates a DataLoader from 'dataset', which returns (image, target).
    Each target is expected to have {'mask', 'flows'}, for example.

    We will plot:
      - Image
      - Mask
      - Flows (all channels, e.g., shape (3, H, W)) as grayscale
    """
    os.makedirs(output_dir, exist_ok=True)

    # batch_size=1 for easy visualization of single samples
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    for i, (images, targets) in enumerate(dataloader):
        image = images[0]   # shape: (C, H, W)
        target = targets[0] # dict with e.g. {"mask": mask_tensor, "flows": flows_tensor}

        # Convert image to NumPy for plotting
        # shape => (H, W, C)
        img_np = image.permute(1, 2, 0).cpu().numpy()

        # Extract mask and flows from the target
        mask_tensor = target["mask"]  # e.g. shape (H, W)
        flows_tensor = target["flows"] # e.g. shape (3, H, W)

        # Convert these to NumPy as well
        mask_np = mask_tensor.cpu().numpy()
        flows_np = flows_tensor.cpu().numpy()  # shape (3, H, W)

        # Create a figure with 5 columns (for the image, mask, and the 3 flow channels)
        plt.figure(figsize=(15, 3))

        # 1) Plot the image
        plt.subplot(1, 5, 1)
        plt.imshow(img_np)
        plt.title("Image")
        plt.axis("off")

        # 2) Plot the mask
        plt.subplot(1, 5, 2)
        # If mask_np is (H, W), we can show it in gray
        # If it's (1, H, W), do mask_np[0]
        if mask_np.ndim == 3 and mask_np.shape[0] == 1:
            plt.imshow(mask_np[0], cmap="gray")
        else:
            plt.imshow(mask_np, cmap="gray")
        plt.title("Mask")
        plt.axis("off")

        # 3) Plot each flow channel in grayscale
        # flows_np is shape (3, H, W). We'll show each channel.
        for flow_idx in range(flows_np.shape[0]):
            plt.subplot(1, 5, 3 + flow_idx)
            plt.imshow(flows_np[flow_idx], cmap="gray")
            plt.title(f"Flow {flow_idx}")
            plt.axis("off")

        # Save figure
        save_path = os.path.join(output_dir, f"sample_{i}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved sample {i} to {save_path}")

        # Stop after 5 samples to avoid saving too many images
        if i == 4:
            break

if __name__ == "__main__":
    # Example usage:
    image_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/train/000.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/train/100.tif",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033.tif",
    ]
    mask_paths = [
        "/mnt/RSX/cellpose_3ch/Dataset/train/000_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/100_seg.npy",
        "/mnt/RSX/cellpose_3ch/Dataset/train/033_seg.npy",
    ]

    dataset = CellposeDataset(
        image_paths=image_paths,
        mask_paths=mask_paths
    )

    test_dataset_and_save(dataset, output_dir="/home/adrit/home/paracell/paracell/segmentation")
