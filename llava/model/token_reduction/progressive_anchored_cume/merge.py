# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------

import math
from typing import Callable, Tuple

import torch


def do_nothing(x, mode=None):
    return x


def mask_soft_matching(
    metric: torch.Tensor,
    labels: torch.Tensor,
    r: int,
    class_token: bool = False,
    distill_token: bool = False,
) -> Tuple[Callable, Callable]:
    """
    Applies ToMe for token pairs with the same labels

    metric size is [batch, tokens, channels].
    labels size is [batch, tokens, #clusters]
    r indicates the number of tokens to remove

    Extra args:
     - class_token: Whether or not there's a class token.
     - distill_token: Whether or not there's also a distillation token.

    When enabled, the class token and distillation tokens won't get merged.
    """

    protected = int(class_token) + int(distill_token)

    def split(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        prefix_tokens = x[:, :protected, :]
        patch_tokens = x[:, protected:, :]
        return prefix_tokens, patch_tokens
    
    _, metric = split(metric)
    _, labels = split(labels)

    with torch.no_grad():
        is_matchable = torch.bmm(labels, labels.transpose(1, 2))  # (batch, tokens, tokens)
        is_matchable = torch.triu(is_matchable, diagonal=1).bool()  # Keep upper triangular to avoid duplicate pairs and self-pairs
        t = is_matchable.view(is_matchable.shape[0], -1).sum(dim=-1)  # number of valid pairs # (batch,)
        assert (t[0] == t).all(), f"Expected all samples in the batch to have the same number of valid pairs, but got {t}"
        r = min(r, t)

        if r <= 0:
            return do_nothing

        metric = metric / metric.norm(dim=-1, keepdim=True) # (batch, tokens, dim)
        a = b = metric # (batch, tokens, dims)
        scores = torch.bmm(a, b.transpose(-1, -2)) # (batch, tokens, tokens)
        scores = scores.masked_fill(~is_matchable, float('-inf')) # Only consider matchable pairs for merging

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # Unmerged Tokens
        src_idx = edge_idx[..., :r, :]  # Merged Tokens
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)
        # sanity check to make sure src and dst share the same labels
        n, _, c = labels.shape
        src_labels = labels.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst_labels = labels.gather(dim=-2, index=dst_idx.expand(n, r, c))
        if not (src_labels == dst_labels).all():
            raise ValueError("Source and destination tokens for merging do not have the same labels")
        # sanity check to make sure src and dst doesn't overlap
        if (src_idx == dst_idx.transpose(1, 2)).any():
            raise ValueError("Source and destination tokens for merging overlap")

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        prefix, x = split(x)
        src = dst = x
        n, t1, c = src.shape
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)
        dst = dst.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))

        return torch.cat([prefix, dst], dim=1)
        
    return merge


def merge_wavg(
    merge: Callable, x: torch.Tensor, size: torch.Tensor = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies the merge function by taking a weighted average based on token size.
    Returns the merged tensor and the new token sizes.
    """
    if size is None:
        size = torch.ones_like(x[..., 0, None])

    x = merge(x * size, mode="sum")
    size = merge(size, mode="sum")

    x = x / size
    return x, size


def merge_source(
    merge: Callable, x: torch.Tensor, source: torch.Tensor = None
) -> torch.Tensor:
    """
    For source tracking. Source is an adjacency matrix between the initial tokens and final merged groups.
    x is used to find out how many tokens there are in case the source is None.
    """
    if source is None:
        n, t, _ = x.shape
        source = torch.eye(t, device=x.device)[None, ...].expand(n, t, t)

    source = merge(source, mode="amax")
    return source
