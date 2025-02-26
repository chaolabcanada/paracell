from torch.utils.data import DataLoader
from dataset import CellposeDataset
import os
import matplotlib.pyplot as plt

def test_dataset_and_save(dataset, output_dir="test_output"):
    os.makedirs(output_dir, exist_ok=True)

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    for i, (img, mask) in enumerate(dataloader):
        img_np = img[0].permute(1, 2, 0).cpu().numpy()
        mask_np = mask[0].cpu().numpy()

        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(img_np)
        plt.title("Image")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(mask_np, cmap="gray")
        plt.title("Mask")
        plt.axis("off")

        save_path = os.path.join(output_dir, f"sample_{i}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved sample {i} to {save_path}")
        if i == 4:
            break

image_paths = [
    "/mnt/RSX/cellpose_3ch/Dataset/train/000.tif",
    "/mnt/RSX/cellpose_3ch/Dataset/train/100.tif",
    "/mnt/RSX/cellpose_3ch/Dataset/train/033.tif",
]  # Add more image paths if needed

mask_paths = [
    "/mnt/RSX/cellpose_3ch/Dataset/train/000_seg.npy",
    "/mnt/RSX/cellpose_3ch/Dataset/train/100_seg.npy",
    "/mnt/RSX/cellpose_3ch/Dataset/train/033_seg.npy",
]  # Make sure these correspond to the images

dataset = CellposeDataset(
    image_paths=image_paths,
    mask_paths=mask_paths
)

# Call the test function
test_dataset_and_save(dataset, output_dir="/home/adrit/home/paracell/paracell/segmentation")