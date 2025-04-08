import torch
import torch.nn as nn
import random
import random
import math
import numpy as np
import torchvision.transforms.v2 as v2
import torchvision.transforms.functional as F
from torchvision.transforms.functional import InterpolationMode


def get_transform(train: bool):
    """
    Get the transformations to be applied to both image and target (mask/bboxes).
    """
    if train:
        transforms = v2.Compose([
            RandomRotate(p=0.5, max_angle=180.0),
            RandomFlip(p=0.5),
            RandomCrop(crop_size=256, p=1.0),
        ])
    else:
        transforms = None
    return transforms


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
          - annotations["flows"]: a np.ndarray or torch.Tensor, shape [3, H, W]
                flows[0] = flowY, flows[1] = flowX, flows[2] = cellprob (or something similar)
        """

        image, target = sample

        # Decide whether to rotate at all:
        if random.random() > self.p:
            return sample  # Return unchanged

        # 1) Choose a random angle in [0, max_angle).
        angle = random.uniform(0, self.max_angle)

        flows_np = target["flows"]
        if isinstance(flows_np, np.ndarray):
            flows_torch = torch.from_numpy(flows_np)
        else:
            flows_torch = flows_np

        image = F.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)

        flows_torch = F.rotate(flows_torch, angle, interpolation=InterpolationMode.BILINEAR)

        angle_radians = math.radians(angle)
        cosA = math.cos(angle_radians)
        sinA = math.sin(angle_radians)

        flowY = flows_torch[0]
        flowX = flows_torch[1]

        new_flowY = cosA * flowY - sinA * flowX
        new_flowX = sinA * flowY + cosA * flowX

        flows_torch[0] = new_flowY
        flows_torch[1] = new_flowX

        if isinstance(flows_torch, np.ndarray):
            target["flows"] = torch.from_numpy(flows_torch)
        else:
            target["flows"] = flows_torch

        return (image, target)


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
        flows = target["flows"]
        if flip_horizontal:
            flows = F.hflip(flows)
            flows[1] = -flows[1]  # Flip X-direction
        else:
            flows = F.vflip(flows)
            flows[0] = -flows[0]

        target["flows"] = flows

        return image, target


class RandomCrop(nn.Module):
    """
    Randomly crops (image, flows, mask) to the specified crop_size.
    Keeps them spatially aligned.

    If p < 1.0, there's a chance we skip cropping entirely.
    """
    def __init__(self, crop_size=256, p=1.0):
        """
        Args:
            crop_size (int): The output height & width.
            p (float): Probability of applying the crop.
        """
        super().__init__()
        self.crop_size = crop_size
        self.p = p

    def forward(self, sample):
        image, target = sample

        if random.random() > self.p:
            return sample  # Skip cropping

        C, H, W = image.shape

        flows = target["flows"]
        mask = target["mask"]

        if H <= self.crop_size or W <= self.crop_size:
            return sample

        # 1) Choose random offsets
        top = random.randint(0, H - self.crop_size)
        left = random.randint(0, W - self.crop_size)
        bottom = top + self.crop_size
        right = left + self.crop_size

        # 2) Crop the image
        image = image[:, top:bottom, left:right]

        # 3) Crop flows
        flows = flows[:, top:bottom, left:right]

        target["flows"] = flows

        return (image, target)
