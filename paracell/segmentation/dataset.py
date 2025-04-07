import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.v2 as v2
from cellpose.dynamics import labels_to_flows
from cellpose.transforms import normalize_img
from paracell.segmentation.transforms import get_transform




def random_crop_reshape(image: np.ndarray, mask: np.ndarray, flows: np.ndarray):
    """Randomly crops the image, mask, and flows to 256x256.
    Pads smaller images with corresponding default values.

    Args:
        image (np.ndarray): The image to crop.
        mask (np.ndarray): The mask to crop.
        flows (np.ndarray): The flows to crop.

    Returns:
        tuple: A tuple containing the cropped image, mask,\
            and flows. All cropped to 256x256.
    """
    height, width, _ = image.shape

    if height < 256 or width < 256:
        old_height, old_width = image.shape[:2]

        # New height/width
        height = max(height, 256)
        width = max(width, 256)

        old_image = image
        old_masks = mask
        old_flows = flows

        # Create new image, mask, and flows
        image = np.zeros((height, width, 3), dtype=image.dtype)
        image[:old_height, :old_width, :] = old_image
        mask = np.zeros((height, width), dtype=mask.dtype)
        mask[:old_height, :old_width] = old_masks

        flows = np.zeros((3, height, width), dtype=np.float32)
        for i, flow in enumerate(old_flows):
            flows[i][:old_height, :old_width] = flow


    # Crop randomly to 256x256
    top = 0 if height == 256 else np.random.randint(0, height - 256)
    left = 0 if width == 256 else np.random.randint(0, width - 256)
    
    row_slice = slice(top, top+256)
    col_slice = slice(left, left+256)

    image = image[row_slice, col_slice, :]
    mask = mask[row_slice, col_slice]
    flows = flows[:, row_slice, col_slice]

    return image, mask, flows


class CellposeDataset(Dataset):
    def __init__(
        self, 
        image_paths, 
        mask_paths,
        transforms=None,
        resize=None,
        normalize=True,
        test_mode=False
    ):
        """
        Args:
            image_paths (list): Paths to the images (e.g. .tif, .png).
            mask_paths (list): Paths to the corresponding .npy files containing 
                               'masks' & 'cl_computed_flows'.
            transforms (callable, optional): v2 transforms that accept a sample dict 
                                             {"image":..., "mask":...}.
            resize (tuple, optional): (width, height) for resizing.
            normalize (bool, optional): If True, scales image pixel values to [0,1].
            test_mode (bool, optional): Test mode returns the raw images as numpy\
                arrays, uncroped and unaugmented.
        """
        assert len(image_paths) == len(mask_paths), (
            "Number of images must match the number of masks."
        )
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transforms = transforms
        self.resize = resize
        self.normalize = normalize
        self.test_mode = test_mode

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # --------------------
        # 1) Load the image (as BGR, then convert to RGB)
        # --------------------
        img_path = self.image_paths[idx]
        image_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Image not found or unable to read: {img_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # --------------------
        # 2) Load the .npy data => "masks" and "cl_computed_flows"
        # --------------------
        mask_npy_path = self.mask_paths[idx]
        if not mask_npy_path.endswith('.npy'):
            raise ValueError(f"Expected .npy file for mask, got {mask_npy_path}")

        mask_data = np.load(mask_npy_path, allow_pickle=True).item()
        # Extract the single-channel segmentation mask
        mask = mask_data.get('masks', None)
        # Extract the flows from index [1:4]
        flows = mask_data.get('cl_computed_flows', None)

        if mask is None:
            raise ValueError(f"Could not find 'masks' in {mask_npy_path}")
        
        # Recompute flows from masks.
        if flows is None:
            flows = labels_to_flows([mask], device=torch.device("cpu"))[0]

        # flows[1:4] will be e.g. shape (3, H, W) if that's how you stored them
        flows = flows[1:4]

        # --------------------
        # 3) (Optional) Resize image, mask, and flows
        # --------------------
        if self.resize is not None:
            w, h = self.resize
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
            # For discrete masks, we usually do NEAREST:
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            # If flows has shape (3, H, W), you must resize each channel:
            resized_flows = []
            for c in range(flows.shape[0]):
                flow_c = cv2.resize(flows[c], (w, h), interpolation=cv2.INTER_LINEAR)
                resized_flows.append(flow_c)
            flows = np.stack(resized_flows, axis=0)  # shape (3, h, w)

        # --------------------
        # 4) Applies cellpose normalization to have 0.0 as 1st percentile and 1.0
        # as 99th percentile.
        # Loaded image may not be in range [0, 1]
        # TODO: change this to use pytorch normalization in the future.
        # --------------------
        if self.normalize:
            image = normalize_img(image, normalize=True, axis=-1)
            image = np.clip(image, 0, 1)

        # Temp fix for no rescaling
        if not self.test_mode and self.resize is None:
            image, mask, flows = random_crop_reshape(image, mask, flows)

        # if isinstance(flows_np, np.ndarray):
        flows = torch.from_numpy(flows)

        # If they come back as NumPy arrays, convert them to Torch Tensors.
        if isinstance(image, np.ndarray) and not self.test_mode:
            # For 3D images (H, W, C)
            image = torch.from_numpy(image).permute(2, 0, 1).float()

        target = {
            "image_id": idx,
            "mask": mask,        # shape (H, W) or (1, H, W)
            "flows": flows,   # shape (3, H, W)
        }


        # TODO: transform right before returning. pass image and target as arguments for the augmentations

        sample = (image, target)

        if self.transforms and not self.test_mode:
            sample = self.transforms(sample)   # <--- calls RandomRotate

        # After transform, unpack the sample so we can turn the image
        # into a torch.Tensor, etc.
        image, target = sample

        
        return image, target
# return image and target dictionary (mask, cl_computed_flows(a big array from 1 to 3))