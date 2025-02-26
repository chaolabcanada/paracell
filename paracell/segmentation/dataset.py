import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# NOTE: For now i have kept image and mask paths to be a list. let me know if we need to change this.
class CellposeDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, target_transform=None, 
                 resize=None, normalize=True, is_train=True):
        """
        Args:
            image_paths (list): List of file paths to the images (e.g. .tif).
            mask_paths (list): List of file paths to the corresponding masks (e.g. .npy).
            transform (callable, optional): Optional transform to apply to the image.
            target_transform (callable, optional): Optional transform to apply to the mask.
            resize (tuple, optional): Desired output size as (width, height).
                                      If provided, images and masks are resized to this.
            normalize (bool, optional): If True, scales image pixel values to [0, 1]. Kind of important in our case.
            is_train (bool, optional): If we want to apply train transforms. Test images are raw images.
        """
        assert len(image_paths) == len(mask_paths), (
            "Number of images must match the number of masks."
        )
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.target_transform = target_transform
        self.resize = resize
        self.normalize = normalize

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # --------------------
        # 1) Load the image
        # --------------------
        img_path = self.image_paths[idx]
        # print(idx)
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Image not found or unable to read: {img_path}")
        
        # Convert BGR (OpenCV default) to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # --------------------
        # 2) Load the mask
        # --------------------
        mask_path = self.mask_paths[idx]
        # mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        # print("Mask shape:", mask.shape)
        if mask_path.endswith('.npy'):
            print("nahhhh")
            # Use .item() because your .npy file stores a dictionary
            mask_data = np.load(mask_path, allow_pickle=True).item()
            mask = mask_data.get('masks', None)
            if mask is None:
                raise ValueError(f"'masks' key not found in {mask_path}")
            print("Mask shape:", mask.shape)
        else:
            print("rahhh")
            # Fallback for non-.npy mask files (just in case i added lol)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            print("Mask shape:", mask.shape)
        if mask is None:
            raise ValueError(f"Mask not found or unable to read: {mask_path}")

        if not self.is_train:
            return image, {
                "masks": mask,
                "image_id": idx
            }
        # --------------------
        # 3) (Optional) Resize
        # --------------------
        if self.resize is not None:
            w, h = self.resize 
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # --------------------
        # 4) (Optional) Normalize image
        # --------------------
        if self.normalize:
            image = image.astype(np.float32) / 255.0

        # --------------------
        # 5) Convert to tensors
        # --------------------
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float()

        if self.target_transform:
            mask = self.target_transform(mask)
        else:
            mask = torch.from_numpy(mask).long()

        return image, {
            "masks": mask,
            "image_id": idx
        }
