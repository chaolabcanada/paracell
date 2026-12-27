import math
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.functional as F
import torchvision.transforms.v2 as v2
from torchvision.transforms.functional import InterpolationMode


def get_transform(train: bool):
    """
    Get the transformations to be applied to both image and target (mask/bboxes).

    Args:
        train(bool): Whether to get the training or validation transforms.

    Returns:
        torchvision.transforms.Compose: The transformations to be applied.
    """
    if train:
        transforms = v2.Compose(
            [
                # RandomResize(scale_range=(0.75, 1.25), p=0.8),
                RandomCrop(crop_size=256, p=1.0),
                RandomRotate(p=0.5, max_angle=180.0),
                RandomFlip(p=0.5),
            ]
        )
    else:
        transforms = None
    return transforms


class RandomRotate(nn.Module):
    """
    Randomly rotate the (image, flows) by an angle in [0, max_angle).
    Applies:
    1. A spatial rotation to the image and flows.
    2. A vector rotation to the flows' (flowY, flowX).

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

        flowY = flows_torch[1]
        flowX = flows_torch[2]

        new_flowY = cosA * flowY - sinA * flowX
        new_flowX = sinA * flowY + cosA * flowX

        flows_torch[1] = new_flowY
        flows_torch[2] = new_flowX

        if isinstance(flows_torch, np.ndarray):
            target["flows"] = torch.from_numpy(flows_torch)
        else:
            target["flows"] = flows_torch

        return (image, target)


class RandomFlip(nn.Module):
    """
    Randomly flips (image, flows) horizontally or vertically with probability `p`.
    Updates the flow vector directions correctly.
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
            flows[2] = -flows[2]  # Flip X-direction
        else:
            flows = F.vflip(flows)
            flows[1] = -flows[1]

        target["flows"] = flows

        return image, target


class RandomCrop(nn.Module):
    """
    Randomly crops (image, flows) to the given crop_size. If either the
    image height or width is smaller than the crop size, we skip the crop
    and return the original sample (no padding added).

    Args:
        crop_size (int or tuple): Desired (height, width) to crop.
        p (float): Probability of applying the transform.
    """

    def __init__(self, crop_size=256, p=1.0, fill=0):
        super().__init__()
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        self.crop_size = crop_size
        self.p = p
        self.fill = fill

    def forward(self, sample):
        image, target = sample
        if torch.rand(1).item() > self.p:
            return image, target  # Skip

        crop_h, crop_w = self.crop_size
        _, h_img, w_img = image.shape

        # Step 1: Pad if needed
        pad_h = max(crop_h - h_img, 0)
        pad_w = max(crop_w - w_img, 0)

        if pad_h > 0 or pad_w > 0:
            padding = [
                pad_w // 2,
                pad_h // 2,
                pad_w - pad_w // 2,
                pad_h - pad_h // 2,
            ]  # left, top, right, bottom
            image = F.pad(image, padding, fill=self.fill)
            target["flows"] = F.pad(target["flows"], padding, fill=self.fill)

        # Step 2: Now image is big enough to crop — safe to do
        i, j, h, w = T.RandomCrop.get_params(image, output_size=(crop_h, crop_w))

        # Crop the image
        image = F.crop(image, top=i, left=j, height=h, width=w)

        # Crop the flows in the same manner
        flows = target["flows"]
        flows = F.crop(flows, top=i, left=j, height=h, width=w)

        target["flows"] = flows

        return image, target


class RandomResize(nn.Module):
    """
    Randomly resizes the (image, flows) to a new size scaled by a random factor.

    Args:
        scale_range (tuple): Tuple of (min_scale, max_scale). For example, (0.75, 1.25)
        p (float): Probability of applying the transform.
    """

    def __init__(self, scale_range=(0.75, 1.25), p=1.0):
        super().__init__()
        self.min_scale, self.max_scale = scale_range
        self.p = p

    def forward(self, sample):
        image, target = sample
        if torch.rand(1).item() > self.p:
            return image, target  # Skip

        _, h, w = image.shape

        # Choose a random scale factor
        scale = random.uniform(self.min_scale, self.max_scale)
        new_h = int(h * scale)
        new_w = int(w * scale)

        # Resize image and flows
        image = F.resize(image, size=[new_h, new_w], interpolation=InterpolationMode.BILINEAR)

        flows = target["flows"]
        flows = F.resize(flows, size=[new_h, new_w], interpolation=InterpolationMode.BILINEAR)

        target["flows"] = flows
        return image, target
