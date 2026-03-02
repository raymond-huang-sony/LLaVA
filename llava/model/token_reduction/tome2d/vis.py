# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------

import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from scipy.ndimage import binary_erosion
except ImportError:
    pass  # Don't fail if scipy is not installed. It's only necessary for this one file.


def generate_colormap(N: int, seed: int = 0) -> List[Tuple[float, float, float]]:
    """Generates a equidistant colormap with N elements."""
    random.seed(seed)

    def generate_color():
        return (random.random(), random.random(), random.random())

    return [generate_color() for _ in range(N)]


def make_visualization(
    img: Image, source: torch.Tensor, patch_size: int = 16, class_token: bool = True
) -> Image:
    """
    Create a visualization like in the paper.

    Args:
     -

    Returns:
     - A PIL image the same size as the input.
    """

    img = np.array(img.convert("RGB")) / 255.0
    source = source.detach().cpu().float()

    if source.dim() == 3:
        source = source[0]
    elif source.dim() != 2:
        raise ValueError(f"Expected source to have 2 or 3 dims, but got shape {tuple(source.shape)}")

    # get height and width of the image
    h, w, _ = img.shape
    assert h == w, "Only square images are supported for visualization"

    # get number of patches in height and width according to patch_size
    assert h % patch_size == 0 and w % patch_size == 0, f"Image dimensions must be divisible by patch_size={patch_size}"
    ph = h // patch_size
    pw = w // patch_size
    n_src = ph * pw

    # remove class token entries if needed
    if class_token:
        source = source[1:, 1:]

    # split the image into patches
    patches = img.reshape(ph, patch_size, pw, patch_size, 3).transpose(0, 2, 1, 3, 4)
    patches = patches.reshape(n_src, patch_size * patch_size * 3)

    # `source` is a adjacent matrix between patches of the target image and the `img`
    # for each patch in the target image, take the average of its connected patches from the `img` according to `source`
    if (source.sum(1) == 0).any():
        nempty = sum(source.sum(1) == 0)
        print(f"Found {nempty} target patches having no connection to any source patch")
    weights = source.clamp(min=0)
    denom = weights.sum(dim=1, keepdim=True)
    safe_denom = denom.clamp(min=1e-6)
    weights = weights / safe_denom

    target_patches = weights @ torch.from_numpy(patches).to(weights.device, weights.dtype)

    # build target image
    th = tw = int(target_patches.shape[0] ** 0.5)
    target_img = target_patches.view(th, tw, patch_size, patch_size, 3)
    target_img = target_img.permute(0, 2, 1, 3, 4).reshape(th * patch_size, tw * patch_size, 3)
    target_img = target_img.clamp(0, 1).numpy()

    # resize the target image to the same size as the input image
    target_img = Image.fromarray(np.uint8(target_img * 255)).resize((w, h), Image.BILINEAR)

    # return the target image
    return target_img