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

def topk_cycle_free_edges(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    N, _ = scores.shape
    flat = scores.view(-1) # (N*N,)
    sorted_idx = torch.argsort(flat, descending=True) # sorted flat indices

    # Union-Find with path compression
    parent = list(range(N))  # parent[i] = parent of node i, initially itself

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:        # path compression
            parent[x], x = root, parent[x]
        return root

    edges_added = 0

    for flat_i in sorted_idx.tolist():
        if edges_added >= k:
            break
        if flat[flat_i].item() == float('-inf'):
            break                           # no more valid pairs
        u, v = flat_i // N, flat_i % N
        pu, pv = find(u), find(v)
        if pu != pv:                        # different components: safe to merge
            parent[pu] = pv
            edges_added += 1

    # Derive component IDs directly from the Union-Find parent array.
    # Calling find() on every node applies path compression and returns the root.
    # We then assign consecutive integer IDs to distinct roots.
    root_to_id: dict[int, int] = {}
    comp_ids_list: list[int] = []
    for i in range(N):
        root = find(i)
        if root not in root_to_id:
            root_to_id[root] = len(root_to_id)
        comp_ids_list.append(root_to_id[root])

    num_comps = len(root_to_id)   # == N - edges_added when no cycles
    return comp_ids_list, num_comps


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

        # TODO: add constraint to r
        # t = is_matchable.view(is_matchable.shape[0], -1).sum(dim=-1)  # number of valid pairs # (batch,)
        # assert (t[0] == t).all(), f"Expected all samples in the batch to have the same number of valid pairs, but got {t}"
        # r = min(r, t)
        # if r <= 0:
        #     return do_nothing

        metric = metric / metric.norm(dim=-1, keepdim=True) # (batch, tokens, dim)
        a = b = metric # (batch, tokens, dims)
        scores = torch.bmm(a, b.transpose(-1, -2)) # (batch, tokens, tokens)
        scores = scores.masked_fill(~is_matchable, float('-inf')) # Only consider matchable pairs for merging

        # determine tensor dimensions
        B, N, _ = scores.shape
        num_components = N - r # exactly N-r components after r cycle-free merges, at least one component need to be left
        # Kruskal-style maximum spanning forest + assignment matrix
        # To guarantee exactly N-r connected components we use a greedy Union-Find
        # approach (Kruskal's algorithm):
        #   - iterate over candidate pairs in descending score order
        #   - only accept a pair if the two endpoints belong to different components
        #   - each accepted edge merges exactly two components → r edges → N-r components
        # This avoids cycles by construction, so no edge is "wasted".
        assignment = torch.zeros(B, N, num_components, dtype=scores.dtype, device=scores.device)
        scores_cpu = scores.cpu()
        for b_idx in range(B):
            # Kruskal Union-Find: returns comp_ids list and number of components
            comp_ids_list, num_comps = topk_cycle_free_edges(scores_cpu[b_idx], r)
            comp_ids = torch.tensor(comp_ids_list, dtype=torch.long, device=scores.device)
            # build assignment matrix: one-hot encoding of component membership for each token
            one_hot = torch.zeros(N, num_comps, dtype=scores.dtype, device=scores.device)
            one_hot.scatter_(1, comp_ids.unsqueeze(1), 1.0)
            # Clamp only as a safety guard when valid pairs < r (edges_added < r)
            actual = min(num_comps, num_components)
            assignment[b_idx, :, :actual] = one_hot[:, :actual]

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        prefix, x = split(x)
        # assignment: (B, N, num_components) — one-hot membership matrix from outer scope
        # x:          (B, N, D)
        # goal:       reduce tokens in the same component → (B, num_components, D)
        A = assignment.to(dtype=x.dtype)  # ensure dtype matches x
        if mode == "sum":
            # Each output component = sum of its member tokens
            merged = torch.bmm(A.transpose(1, 2), x) # (B, num_components, D)
        elif mode == "mean":
            counts = A.sum(dim=1).unsqueeze(-1).clamp(min=1)   # (B, num_components, 1)
            merged = torch.bmm(A.transpose(1, 2), x) / counts  # (B, num_components, D)
        elif mode == "amax":
            # Mask out non-member tokens with -inf, then take max over token dim
            mask = A.transpose(-2, -1).unsqueeze(-1) # (B, num_comp, N, 1)
            merged = x.unsqueeze(1).masked_fill(~mask.bool(), float('-inf')).amax(dim=2) # (B, num_comp, D)
        else:
            raise ValueError(f"Unsupported merge mode: {mode!r}")

        return torch.cat([prefix, merged], dim=1)
        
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
