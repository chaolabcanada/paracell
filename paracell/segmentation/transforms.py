import torch
import torch.nn as nn
import random
import random
import math
import numpy as np
import torchvision.transforms.v2 as v2
import torchvision.transforms.functional as F
from torchvision.transforms.functional import InterpolationMode


class MyCompose(nn.Module):
    def __init__(self, transforms):
        super().__init__()
        self.transforms = transforms

    def forward(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample
    

# def get_transform(train: bool):
#     if train:
#         return MyCompose([
#             RandomRotate(p=0.5, max_angle=180.0),
#             RandomFlip(p=0.5)
#         ])
#     else:
#         return None

def get_transform(train: bool):
    """
    Get the transformations to be applied to both image and target (mask/bboxes).
    """
    if train:
        transforms = v2.Compose([
            RandomRotate(p=0.5, max_angle=180.0),
            RandomFlip(p=0.5)
        ])
    else:
        transforms = None
    return transforms


#TODO: we dont need to do aug on masks. (no aug for eval)
class RandomRotate(nn.Module):
    """
    Randomly rotate the (image, mask, flows) by an angle in [0, max_angle).
    Applies:
      1) A spatial rotation to the image, mask, and flows.
      2) A vector rotation to the flows' (flowY, flowX).

    The mask is rotated with nearest-neighbor interpolation.
    The image & flows use bilinear interpolation.
    """

    def __init__(self, p=0.5, max_angle=180.0):
        """
        Args:
            p (float): Probability of applying the rotation.
            max_angle (float): Maximum rotation angle in degrees (0..max_angle).
        """
        super().__init__()
        self.p = p
        self.max_angle = max_angle

    def forward(self, sample):
        """
        sample is expected to be (image, annotations):
          - image: a torch.Tensor of shape [C, H, W]
          - annotations["mask"]: a np.ndarray or torch.Tensor, shape (H, W) or [1, H, W]
          - annotations["flows"]: a np.ndarray or torch.Tensor, shape [3, H, W]
                flows[0] = flowY, flows[1] = flowX, flows[2] = cellprob (or something similar)
        """

        # print("RandomRotate received:", type(sample))
        # print("Sample:", sample)
        image, target = sample

        # Decide whether to rotate at all:
        if random.random() > self.p:
            # print("broken")
            return sample  # Return unchanged

        # 1) Choose a random angle in [0, max_angle).
        angle = random.uniform(0, self.max_angle)

        # 2) Convert mask from np.ndarray -> torch.Tensor (if needed).
        # mask_np = annotations["mask"]
        # if isinstance(mask_np, np.ndarray):
        #     mask_torch = torch.from_numpy(mask_np)
        # else:
        #     mask_torch = mask_np

        # 3) Convert flows from np.ndarray -> torch.Tensor (if needed).
        flows_np = target["flows"]
        if isinstance(flows_np, np.ndarray):
            flows_torch = torch.from_numpy(flows_np)
        else:
            flows_torch = flows_np

        # --- Rotate the image spatially ---
        # Use bilinear interpolation for the image (shape [C, H, W]).
        image = F.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)

        # --- Rotate the mask spatially ---
        # Use nearest-neighbor for masks.  If it's 2D, expand to shape [1, H, W].
        # if mask_torch.ndim == 2:
        #     mask_torch = mask_torch.unsqueeze(0)
        #     mask_torch = F.rotate(mask_torch, angle, interpolation=InterpolationMode.NEAREST)
        #     mask_torch = mask_torch.squeeze(0)
        # else:
        #     mask_torch = F.rotate(mask_torch, angle, interpolation=InterpolationMode.NEAREST)

        # --- Rotate the flows spatially ---
        # They are shape [3, H, W]. Bilinear interpolation is okay for the "flow" channels as images.
        flows_torch = F.rotate(flows_torch, angle, interpolation=InterpolationMode.BILINEAR)

        # --- Now rotate the 2D flow vectors themselves ---
        # First 2 channels are (flowY, flowX). For each pixel, apply:
        #   [flowY'] = [ cosA  -sinA ] [ flowY ]
        #   [flowX']   [ sinA   cosA ] [ flowX ]
        angle_radians = math.radians(angle)
        cosA = math.cos(angle_radians)
        sinA = math.sin(angle_radians)

        flowY = flows_torch[0]  # shape (H, W)
        flowX = flows_torch[1]

        new_flowY = cosA * flowY - sinA * flowX
        new_flowX = sinA * flowY + cosA * flowX

        flows_torch[0] = new_flowY
        flows_torch[1] = new_flowX

        # 4) Convert everything back to numpy if originally numpy.
        #    This ensures downstream code still receives np.ndarray.
        # if isinstance(mask_np, np.ndarray):
        #     annotations["mask"] = mask_torch.numpy()
        # else:
        #     annotations["mask"] = mask_torch

        if isinstance(flows_torch, np.ndarray):
            # print("rahhh")
            target["flows"] = torch.from_numpy(flows_torch)
        else:
            target["flows"] = flows_torch

        return (image, target)




# class CellposeAnnotations(TypedDict):
#     image_id: int
#     mask: np.ndarray
#     flows: np.ndarray
# CellposeSample = Tuple[torch.Tensor, CellposeAnnotations]
# # TODO: expected [C, H, W] before augmentation
# # TODO: what is the format of the sample?
# # check on these.
# class RandomFlip(torch.nn.Module):
#     """Randomly flips an image given probability p.
#     Flips are done horizontally or vertically with equal probability.
#     """
#     def __init__(self, p: float = 0.5):
#         super().__init__()
#         self.p = p
#     def forward(self, x: CellposeSample) -> CellposeSample:
#         if torch.rand(1) > self.p:
#             return x
#         image, annotations = x
#         flip_fn = hflip if torch.rand(1) < 0.5 else vflip
#         image = flip_fn(image)
#         annotations["flows"] = flip_fn(annotations["flows"])
#         annotations["mask"] = flip_fn(annotations["mask"]) # assumes masks are torch tensors
#         return image, annotations


class RandomFlip(nn.Module):
    """
    Randomly flips (image, flows) horizontally or vertically with probability `p`.
    Updates the flow vector directions correctly.

    Does NOT flip the mask (as per your requirements).
    """
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, sample):
        image, target = sample

        if torch.rand(1) > self.p:
            return image, target  # No flip

        flip_horizontal = torch.rand(1) < 0.5

        # Flip image
        if flip_horizontal:
            image = F.hflip(image)
        else:
            image = F.vflip(image)

        # Flip flows
        flows = target["flows"]  # torch.Tensor, shape [3, H, W]
        if flip_horizontal:
            flows = F.hflip(flows)
            flows[1] = -flows[1]  # Flip X-direction
        else:
            flows = F.vflip(flows)
            flows[0] = -flows[0]

        target["flows"] = flows

        return image, target
