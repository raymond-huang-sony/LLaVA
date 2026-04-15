import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from llava.model.token_reduction import tome, tome2d


def compute_local_density(image_features: torch.Tensor, window_size: int = 3):
    """
    image_features: (B, H, W, D)
    window_size: the size of the local window to compute density. 
    
    The density of each token is computed as the mean cosine distance between the token and its neighbors within the local window.
    """
    B, H, W, D = image_features.shape
    # normalize features
    image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-8)
    # unfold to get local windows
    image_features = image_features.permute(0, 3, 1, 2)  # (B, D, H, W)
    unfold = nn.Unfold(kernel_size=(window_size, window_size), padding=(window_size//2, window_size//2))
    unfolded = unfold(image_features)  # (B, D*window_size*window_size, H*W)
    unfolded = unfolded.view(B, D, window_size, window_size, H, W)  # (B, D, window_size, window_size, H, W)
    # compute cosine similarity and then distance
    cos_sim = (unfolded * image_features.unsqueeze(2).unsqueeze(2)).sum(dim=1) # (B, window_size, window_size, H, W)
    # normalize cos_sim to (0, 1)
    cos_dist = (1 - cos_sim) / 2
    # valid-neighbor mask (exclude padded positions)
    mask = image_features.new_ones((B, 1, H, W))
    mask = unfold(mask).view(B, window_size, window_size, H, W) # (B, window_size, window_size, H, W)
    mask[:, window_size // 2, window_size // 2, :, :] = 0 # don't take similarity to itself into account
    # average over valid neighbors only
    valid_count = mask.sum(dim=(1, 2)).clamp_min(1.0)  # (B, H, W)
    density = (cos_dist * mask).sum(dim=(1, 2)) / valid_count  # (B, H, W)
    return density


def compute_global_similarity(registers: torch.Tensor, patches: torch.Tensor):
    # compute global saliency by cosine similarity to the register token
    registers = registers.mean(1).unsqueeze(1).unsqueeze(1)
    normed_registers = registers / (registers.norm(dim=-1, keepdim=True) + 1e-8)
    normed_patches = patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)
    return (normed_registers * normed_patches).sum(dim=-1) # (B, H, W)


def compute_saliency(patches: torch.Tensor, registers: torch.Tensor = None, mode: str = 'local'):
    if mode == 'local':
        return compute_local_density(patches)
    elif mode == 'global':
        return compute_global_similarity(registers, patches)
    elif mode == 'local+global':
        local_density = compute_local_density(patches)
        global_similarity = compute_global_similarity(registers, patches)
        return (local_density + global_similarity) / 2
    raise TypeError(f"Unsupported saliency mode: {mode}")


def init_centroid_loc(N: int, K: int):
    """
    Initialize the KxK centroid locations in a NxN grid
    """
    idx = torch.arange(K, dtype=torch.float32)
    start = torch.floor(idx * N / K)
    end = torch.ceil((idx + 1) * N / K)
    centers = (start + end - 1) / 2
    h, w = torch.meshgrid(centers, centers, indexing='ij')
    return torch.stack([h, w], dim=-1)


def compute_spatial_distance_rbf(
    patches_ij: torch.Tensor, centers_ij: torch.Tensor, 
    sigma: float = None, r: int = 3, w: float = 0.1
):
    """
    Compute spatial distance between each token and the cluster centers using RBF Gaussian kernel
    when sigma is not provided, it is estimated by r and w so that the kernel covers a neighborhood of size r with weight w
    given $w = exp(- (r^2) / (2 * sigma^2))$, we can estimate $sigma \sim r / sqrt(-2 * log(w))$
    
    patches_ij: (H*W, 2)
    centers_ij: (K*K, 2)
    return: (K*K, H*W) in (0, 1), larger = closer
    """
    l2_dist = ((patches_ij - centers_ij) ** 2).sum(dim=-1) # (K*K, H*W)
    if sigma is None:
        sigma = r / math.sqrt(-2 * math.log(w))
    return torch.exp(-l2_dist / (2 * sigma ** 2))


def sinkhorn_knopp(scores: torch.Tensor, epsilon: float = 0.05, iterations: int = 3):
    """Balanced assignment with Sinkhorn-Knopp algorithm

    Adapted from https://github.com/facebookresearch/swav/blob/main/main_swav.py#L354-L376

    Args:
        scores (torch.Tensor): Input scores for the Sinkhorn-Knopp algorithm.
        epsilon (float): Regularization parameter.
        iterations (int): Number of iterations.

    Returns:
        torch.Tensor: Balanced assignment matrix.
    """
    Q = torch.exp(scores / epsilon) # (#clusters, #samples)
    *_, K, B = Q.shape

    # make the matrix sums to 1
    sum_Q = torch.sum(Q, dim=(-2, -1), keepdim=True) # (N, 1, 1)
    Q /= sum_Q # (N, K, B)

    for it in range(iterations):
        # normalize each row: total weight per prototype must be 1/K
        sum_of_rows = torch.sum(Q, dim=-1, keepdim=True)
        Q /= sum_of_rows
        Q /= K

        # normalize each column: total weight per sample must be 1/B
        Q /= torch.sum(Q, dim=-2, keepdim=True)
        Q /= B

    Q *= B # the colomns must sum to 1 so that Q is an assignment
    return Q