import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def calc_init_centroid(images: torch.Tensor, num_spixels_width: int, num_spixels_height: int):
    """calculate initial superpixels

    Args:
        images: torch.Tensor
            A Tensor of shape (B, C, H, W)
        spixels_width: int
            initial superpixel width
        spixels_height: int
            initial superpixel height

    Return:
        centroids: torch.Tensor
            A Tensor of shape (B, C, H * W)
        init_label_map: torch.Tensor
            A Tensor of shape (B, H * W)
        num_spixels_width: int
            A number of superpixels in each column
        num_spixels_height: int
            A number of superpixels int each raw
    """
    batchsize, channels, height, width = images.shape
    device = images.device

    centroids = torch.nn.functional.adaptive_avg_pool2d(
        images, (num_spixels_height, num_spixels_width)
    )

    with torch.no_grad():
        num_spixels = num_spixels_width * num_spixels_height
        labels = (
            torch.arange(num_spixels, device=device)
            .reshape(1, 1, *centroids.shape[-2:])
            .type_as(centroids)
        )
        init_label_map = torch.nn.functional.interpolate(
            labels, size=(height, width), mode="nearest"
        ).type_as(centroids)
        init_label_map = init_label_map.repeat(batchsize, 1, 1, 1)

    init_label_map = init_label_map.reshape(batchsize, -1)
    centroids = centroids.reshape(batchsize, channels, -1)

    return centroids, init_label_map


def pairwise_dist(f1, f2):
    return ((f1 * f1).sum(dim=1).unsqueeze(1)
            + (f2 * f2).sum(dim=1).unsqueeze(2)
            - 2 * torch.einsum("bcm, bcn -> bmn", f2, f1))


def get_local_window_mask(
    num_spixels_width: int, num_spixels_height: int, 
    label_map: torch.Tensor, window_size: int, device: torch.device = None
):
    if device is None:
        device = label_map.device
    num_spixels = num_spixels_width * num_spixels_height
    spixels_number = torch.arange(num_spixels, device=device)[None, :, None]
    relative_labels_widths = label_map[:, None] % num_spixels_width - spixels_number % num_spixels_width
    relative_labels_heights = torch.div(label_map[:, None], num_spixels_width, rounding_mode='trunc') - torch.div(spixels_number, num_spixels_width, rounding_mode='trunc')
    assert window_size % 2 == 1, "window_size should be an odd number."
    r = window_size // 2
    mask = torch.logical_and(torch.abs(relative_labels_widths) <= r, torch.abs(relative_labels_heights) <= r)
    return mask


def kmeans(
    centroids: torch.Tensor, 
    pixel_features: torch.Tensor, 
    n_iters: int = 5, 
    temperture: float = 0.01, 
    mask: torch.Tensor = None
):
    permuted_pixel_features = pixel_features.permute(0, 2, 1)  # (B, L, C)
    mask_dist = (~mask) * 1e16
    for _ in range(n_iters):
        dist_matrix = pairwise_dist(pixel_features, centroids) # (B, L', L)
        dist_matrix += mask_dist
        affinity_matrix = (-dist_matrix * temperture).softmax(1)
        centroids = torch.bmm(affinity_matrix.detach(), permuted_pixel_features)
        centroids = centroids / affinity_matrix.detach().sum(2, keepdim=True).clamp_(min=1e-16)
        centroids = centroids.permute(0, 2, 1)
    
    dist_matrix = pairwise_dist(pixel_features, centroids)
    labels = torch.argmin(dist_matrix, dim=1)
    return centroids, labels


def merge(
    pixel_features: torch.Tensor, num_spixels: int, 
    n_iters: int = 5, temperture: float = 0.01, window_size: int = 5
):
    """Token clustering according to Expedite

    Adapted from
    https://github.com/Expedit-LargeScale-Vision-Transformer/Expedit-SAM/blob/main/segment_anything/modeling/hourglass_image_encoder.py

    Args:
        pixel_features (torch.Tensor): patch features of shape (B, H, W, C)
        num_spixels (int): number of superpixels
        n_iters (int, optional): number of iterations. Defaults to 5.
        temperture (float, optional): temperature for softmax. Defaults to 0.01.
        window_size (int, optional): size of the window. Defaults to 5.

    Returns:
        spixel_features (torch.Tensor): superpixel features of shape (B, H', W', C)
        hard_labels (torch.Tensor): hard labels of shape (B, H * W)
    """
    if isinstance(num_spixels, int):
        x = math.isqrt(num_spixels)
        assert x ** 2 == num_spixels, "num_spixels should be a perfect square when it is an integer."
        num_spixels = (x, x)
    assert isinstance(num_spixels, tuple) and len(num_spixels) == 2, "num_spixels should be a tuple of (num_spixels_width, num_spixels_height)."

    # get initial cluster centroids
    pixel_features = pixel_features.permute(0, 3, 1, 2)
    num_spixels_height, num_spixels_width = num_spixels
    num_spixels = num_spixels_width * num_spixels_height
    spixel_features, init_label_map = calc_init_centroid(
        pixel_features, num_spixels_width, num_spixels_height
    )

    # get local window mask
    mask = get_local_window_mask(num_spixels_width, num_spixels_height, init_label_map, window_size)

    # kmeans clustering
    pixel_features = pixel_features.reshape(*pixel_features.shape[:2], -1)  # (B, C, L)
    spixel_features, hard_labels = kmeans(spixel_features, pixel_features, n_iters, temperture, mask)
    
    B, C, _ = spixel_features.shape
    spixel_features = spixel_features.permute(0, 2, 1).reshape(B, num_spixels_height, num_spixels_width, C)
    return spixel_features, hard_labels
