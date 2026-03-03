import math
from networkx import density
import torch
from unittest.mock import patch
from typing import Tuple

from ..anchor import compute_local_density, compute_spatial_distance_rbf, init_centroid_loc, sinkhorn_knopp


def apply_patch(
    model, loc: int, rh: int, rw: int, 
    hw: Tuple[int] = (24,24), pad_token_count: int = 1, 
    rbf_r: int = 5, rbf_w: float = 0.1,
    sinkhorn_iters: int = 3, sinkhorn_epsilon: float = 0.02,
):
    class AnchoredCuMeWrapper(torch.nn.Module):
        def __init__(
            self, original_block, rh, rw, hw, pad_token_count,
            rbf_r, rbf_w, sinkhorn_iters, sinkhorn_epsilon
        ):
            super().__init__()
            self.original_block = original_block
            self.rh = rh
            self.rw = rw
            self.hw = hw
            self.pad_token_count = pad_token_count
            # get initial centroids
            height, width = hw
            assert height == width
            hcenters, _ = height - rh, width - rw
            centers_ij = init_centroid_loc(height, hcenters)
            # compute spatial distance between each token and the cluster centers using RBF Gaussian kernel
            patches_ij = torch.stack(torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij'), dim=-1) # (H, W, 2)
            patches_ij = patches_ij.view(1, -1, 2) # (H*W, 2)
            centers_ij = centers_ij.view(-1, 1, 2) # (K*K, 2)
            rbf_dist = compute_spatial_distance_rbf(patches_ij, centers_ij, r=rbf_r, w=rbf_w) # (K*K, H*W)
            self.rbf_dist = rbf_dist.unsqueeze(0) # (1, K*K, H*W)
            
        def forward(self, x, *args, **kwargs):
            # compute local density
            bsz, seq_len, dim = x.shape
            height = width = math.isqrt(seq_len - pad_token_count)
            assert height * width == seq_len - pad_token_count
            patches = x[:, pad_token_count:, :].view(bsz, height, width, dim)
            density = compute_local_density(patches)
            # combine rbf_dist and density as the affinity of each token to each cluster
            affinity = self.rbf_dist.to(density.device) * density.view(bsz, -1).unsqueeze(1) # (B, K*K, H*W)
            # update affinity with Sinkhorn-Knopp to get balanced assignment
            scores = sinkhorn_knopp(affinity, epsilon=sinkhorn_epsilon, iterations=sinkhorn_iters)
            assigns = scores.argmax(dim=1)
            # compute the new centroids as the mean of the assigned tokens
            mask = torch.zeros_like(scores)
            mask = mask.transpose(-2, -1).scatter(-1, assigns.unsqueeze(-1), 1).transpose(-2, -1) # (B, K*K, H*W)
            # average pooling within each cluster
            centers = torch.bmm(mask, patches.view(bsz, height*width, dim)) # (B, K*K, D)
            centers = centers / mask.sum(-1, keepdim=True).clamp_min(1e-8) # (B, K*K, D)
            # concat the new centroids with the pad tokens and feed into the original block
            x = torch.cat((x[:, :self.pad_token_count, :], centers), dim=1)
            return self.original_block(x, *args, **kwargs)
    
    blocks = model.vision_model.encoder.layers
    original_block = blocks[loc]
    blocks[loc] = AnchoredCuMeWrapper(original_block, rh, rw, hw, pad_token_count, rbf_r, rbf_w, sinkhorn_iters, sinkhorn_epsilon)