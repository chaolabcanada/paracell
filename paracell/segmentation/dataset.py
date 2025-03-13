import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.v2 as v2



def convert_to_2chan(image):
    # Option 1: Convert to grayscale and duplicate the channel
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Create a 2-channel image by stacking the grayscale image twice along the channel axis
    two_chan = np.stack([gray, gray], axis=-1)
    return two_chan


#TODO: make mask work with this, random zoom out might work
def get_transform(train: bool):
    """
    Get the transformations to be applied to both image and target (mask/bboxes).
    """
    if train:
        transforms = v2.Compose([
            v2.RandomHorizontalFlip(0.5),
            v2.RandomVerticalFlip(0.5),
            v2.RandomAffine(
                degrees=(-10, 10),
                scale=(0.8, 1.2),
                translate=(0.1, 0.1),
                shear=(-5, 5)
            ),
            v2.RandomZoomOut(
                fill=0,
                side_range=(1.0, 1.5)
            ),
            v2.RandomIoUCrop(
                min_scale=0.5,
                max_scale=1.0,
                min_aspect_ratio=0.5,
                max_aspect_ratio=2.0,
                sampler_options=None,
                trials=50
            ),
            v2.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.0)),
            # Optional color adjustments:
            # v2.RandomAutocontrast(p=0.5),
            # v2.ColorJitter(brightness=(0.8, 1.1), saturation=(0.8, 1.1), hue=0.05),
            # If you have bounding boxes:
            v2.SanitizeBoundingBoxes()
        ])
    else:
        transforms = v2.Compose([
            # If you need bounding boxes in inference:
            v2.SanitizeBoundingBoxes()
        ])
    return transforms


class CellposeDataset(Dataset):
    def __init__(
        self, 
        image_paths, 
        mask_paths,
        transforms=None,   # We'll apply v2 transforms if provided
        resize=None,
        normalize=True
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
        """
        assert len(image_paths) == len(mask_paths), (
            "Number of images must match the number of masks."
        )
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transforms = transforms
        self.resize = resize
        self.normalize = normalize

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
        # image = convert_to_2chan(image)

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
        if mask is None or flows is None:
            raise ValueError(f"Could not find 'masks' or 'cl_computed_flows' in {mask_npy_path}")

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
        # 4) Normalize the image [0,1] if needed
        # --------------------
        if self.normalize:
            image = image.astype(np.float32) / 255.0
            # Typically you wouldn't normalize the mask or flows in [0,1], 
            # but if you want to for some reason:
            # flows = flows.astype(np.float32) / 255.0  # only if relevant

        # --------------------
        # 5) Build sample dict for v2 transforms
        # --------------------
        # v2 transforms typically look for sample["image"] and sample["mask"] by default.
        # If you want the transforms to apply to flows, you can store them under "mask" 
        # or define a custom key. But usually these transforms won't apply to flows 
        # unless you define a transform that specifically modifies them.
        sample = {
            "image": image,  # shape (H, W, C)
            "mask": mask     # shape (H, W)
        }
        # We'll keep flows separate in the "target" dictionary, so it won't get overwritten 
        # by the transforms pipeline. The v2 transforms won't know about "flows" by default.
        # If you want to apply the same transforms to flows, you'd have to unify the logic.

        # --------------------
        # 6) Apply the v2 transform pipeline (if any)
        # --------------------
        if self.transforms:
            sample = self.transforms(sample)
            # -> This might return Tensors for sample["image"] & sample["mask"]

        # Extract or convert image/mask from the transform pipeline
        image = sample["image"]
        mask = sample["mask"]

        # If they come back as NumPy arrays, convert them to Torch Tensors.
        if isinstance(image, np.ndarray):
            # For 3D images (H, W, C)
            image = torch.from_numpy(image).permute(2, 0, 1).float()

        if isinstance(mask, np.ndarray):
            # If your mask is single-channel, shape => (H, W)
            mask = torch.from_numpy(mask).long()  # shape (H, W)

        # --------------------
        # 7) Build the target dictionary
        # --------------------
        # We keep flows as NumPy or convert to Tensor. Typically if you need them for 
        # training, you'd want them as a Torch Tensor, e.g. shape (3, H, W).
        flows_tensor = torch.from_numpy(flows).float()  # shape (3, H, W)

        target = {
            "mask": mask,        # shape (H, W) or (1, H, W)
            "flows": flows_tensor   # shape (3, H, W)
        }

        # Return the image, and the target dictionary
        return image, target
# return image and target dictionary (mask, cl_computed_flows(a big array from 1 to 3))