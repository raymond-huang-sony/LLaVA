import math
from networkx import density
from unittest.mock import patch
from typing import Tuple

import torch
import torch.nn.functional as F

from ..anchor import compute_saliency, compute_spatial_distance_rbf, init_centroid_loc, sinkhorn_knopp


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
            merge, merge_window_size, saliency='local',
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
            self.saliency = saliency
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
            # compute token-wise saliency
            bsz, seq_len, dim = x.shape
            height = width = math.isqrt(seq_len - self.pad_token_count)
            assert height * width == seq_len - self.pad_token_count
            registers = x[:, :self.pad_token_count, :]
            patches = x[:, self.pad_token_count:, :].view(bsz, height, width, dim)
            saliency = compute_saliency(patches, registers=registers, mode=self.saliency)
            # combine rbf_dist and saliency as the affinity of each token to each cluster
            affinity = self.rbf_dist.to(saliency.device) * saliency.view(bsz, -1).unsqueeze(1) # (B, K*K, H*W)
            # update affinity with Sinkhorn-Knopp to get balanced assignment
            scores = sinkhorn_knopp(affinity, epsilon=self.sinkhorn_epsilon, iterations=self.sinkhorn_iters) # (B, K*K, H*W)
            patches = patches.view(bsz, height*width, dim)
            if self.merge is None:
                assigns = scores.argmax(dim=1)
            elif self.merge == 'local_sim':
                centers = torch.bmm(scores, patches) # (B, K*K, D)
                # compute patch-to-centers cosine similarity
                normed_centers = centers / (centers.norm(dim=-1, keepdim=True) + 1e-8)
                normed_patches = patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)
                similarity = torch.bmm(normed_centers, normed_patches.transpose(1, 2)) # (B, K*K, H*W)
                # keep similarity only if a token is closed enough to a center
                similarity.masked_fill_(~self.adj_mask.to(similarity.device), float('-inf'))
                assigns = similarity.argmax(dim=1)
            elif self.merge == 'singleton':
                centers = torch.bmm(scores, patches) # (B, K*K, D)
                # compute patch-to-centers cosine similarity
                normed_centers = centers / (centers.norm(dim=-1, keepdim=True) + 1e-8)
                normed_patches = patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)
                similarity = torch.bmm(normed_centers, normed_patches.transpose(1, 2)) # (B, K*K, H*W)
                # keep similarity only if a token is close enough to a center
                similarity.masked_fill_(~self.adj_mask.to(similarity.device), float('-inf'))
                # enforce one-to-one assignment: batched GPU greedy bipartite matching
                # greedily assigns each cluster to its best available token, O(K*K * H*W)
                B_s, K2, HW = similarity.shape
                device = similarity.device
                assigns = torch.zeros(B_s, HW, device=device, dtype=torch.long)
                available = torch.ones(B_s, HW, device=device, dtype=torch.bool)
                sim = similarity.detach()
                batch_idx = torch.arange(B_s, device=device)
                for k in range(K2):
                    sim_k = sim[:, k].masked_fill(~available, float('-inf'))  # (B, HW)
                    best = sim_k.argmax(dim=1)  # (B,)
                    assigns[batch_idx, best] = k
                    available[batch_idx, best] = False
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