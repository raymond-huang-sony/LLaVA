import math
from networkx import density
from unittest.mock import patch
from typing import Tuple
from scipy.optimize import linear_sum_assignment

import torch
import torch.nn.functional as F

from ..anchor import compute_local_density, compute_spatial_distance_rbf, init_centroid_loc, sinkhorn_knopp


def apply_patch(
    model, loc: int, rh: int, rw: int, 
    hw: Tuple[int] = (24,24), pad_token_count: int = 1, 
    rbf_r: int = 5, rbf_w: float = 0.1,
    sinkhorn_iters: int = 3, sinkhorn_epsilon: float = 0.02,
    merge: str = None, merge_window_size: int = 5,
):
    class AnchoredCuMeWrapper(torch.nn.Module):
        def __init__(
            self, original_block, rh, rw, hw, pad_token_count,
            rbf_r, rbf_w, sinkhorn_iters, sinkhorn_epsilon,
            merge, merge_window_size,
        ):
            super().__init__()
            self.original_block = original_block
            self.rh = rh
            self.rw = rw
            self.hw = hw
            self.pad_token_count = pad_token_count
            self.rbf_r = rbf_r
            self.rbf_w = rbf_w
            self.sinkhorn_iters = sinkhorn_iters
            self.sinkhorn_epsilon = sinkhorn_epsilon
            self.merge = merge
            self.merge_window_size = merge_window_size
            # get initial centroids
            height, width = hw
            assert height == width
            hcenters, _ = height - rh, width - rw
            centers_ij = init_centroid_loc(height, hcenters)
            # compute spatial distance between each token and the cluster centers using RBF Gaussian kernel
            patches_ij = torch.stack(torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij'), dim=-1) # (H, W, 2)
            patches_ij = patches_ij.view(1, -1, 2) # (H*W, 2)
            centers_ij = centers_ij.view(-1, 1, 2) # (K*K, 2)
            rbf_dist = compute_spatial_distance_rbf(patches_ij, centers_ij, r=self.rbf_r, w=self.rbf_w) # (K*K, H*W)
            self.rbf_dist = rbf_dist.unsqueeze(0) # (1, K*K, H*W)
            self.adj_mask = ((centers_ij - patches_ij).abs() < self.merge_window_size // 2).all(-1).unsqueeze(0) # (1, K*K, H*W)
            assert self.adj_mask.any(1).all(), f"Found invalid tokens with no nearby cluster centers in its local window of size {self.merge_window_size}"
            
        def forward(self, x, *args, **kwargs):
            # compute local density
            bsz, seq_len, dim = x.shape
            height = width = math.isqrt(seq_len - self.pad_token_count)
            assert height * width == seq_len - self.pad_token_count
            patches = x[:, self.pad_token_count:, :].view(bsz, height, width, dim)
            density = compute_local_density(patches)
            # combine rbf_dist and density as the affinity of each token to each cluster
            affinity = self.rbf_dist.to(density.device) * density.view(bsz, -1).unsqueeze(1) # (B, K*K, H*W)
            # update affinity with Sinkhorn-Knopp to get balanced assignment
            scores = sinkhorn_knopp(affinity, epsilon=self.sinkhorn_epsilon, iterations=self.sinkhorn_iters) # (B, K*K, H*W)
            patches = patches.view(bsz, height*width, dim)
            if self.merge is None:
                assigns = scores.argmax(dim=1)
            elif self.merge == 'local_sim':
                centers = torch.bmm(scores, patches) # (B, K*K, D)
                # compute patch-to-centers cosine similarity
                similarity = F.cosine_similarity(centers.unsqueeze(2), patches.unsqueeze(1), dim=-1) # (B, K*K, H*W)
                # keep similarity only if a token is closed enough to a center
                similarity.masked_fill_(~self.adj_mask.to(similarity.device), float('-inf'))
                assigns = similarity.argmax(dim=1)
            elif self.merge == 'singleton':
                centers = torch.bmm(scores, patches) # (B, K*K, D)
                # compute patch-to-centers cosine similarity
                similarity = F.cosine_similarity(centers.unsqueeze(2), patches.unsqueeze(1), dim=-1) # (B, K*K, H*W)
                # keep similarity only if a token is closed enough to a center
                similarity.masked_fill_(~self.adj_mask.to(similarity.device), float('-inf'))
                # enforce one-to-one assignment by Hungarian algorithm
                cost = -similarity.detach().cpu().numpy() # (B, K*K, H*W)
                assert cost.shape[0] == 1, "TODO: batch size > 1 not supported for singleton merge yet"
                row_ind, col_ind = linear_sum_assignment(cost[0])
                assigns = torch.zeros_like(similarity[:, 0, :], dtype=torch.long)
                assigns[0, col_ind] = torch.from_numpy(row_ind).to(assigns.device)
            else:
                raise TypeError(f"Unsupported merge method {self.merge}")
            # compute the new centroids as the mean of the assigned tokens
            mask = torch.zeros_like(scores)
            mask = mask.transpose(-2, -1).scatter(-1, assigns.unsqueeze(-1), 1).transpose(-2, -1) # (B, K*K, H*W)
            # average pooling within each cluster
            centers = torch.bmm(mask, patches) # (B, K*K, D)
            centers = centers / mask.sum(-1, keepdim=True).clamp_min(1e-8) # (B, K*K, D)
            # concat the new centroids with the pad tokens and feed into the original block
            x = torch.cat((x[:, :self.pad_token_count, :], centers), dim=1)
            return self.original_block(x, *args, **kwargs)
    
    blocks = model.vision_model.encoder.layers
    original_block = blocks[loc]
    blocks[loc] = AnchoredCuMeWrapper(original_block, rh, rw, hw, pad_token_count, rbf_r, rbf_w, sinkhorn_iters, sinkhorn_epsilon, merge=merge, merge_window_size=merge_window_size)