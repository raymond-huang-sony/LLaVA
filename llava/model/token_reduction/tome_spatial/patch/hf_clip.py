# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# --------------------------------------------------------


import math
import networkx as nx
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers.models.clip.modeling_clip import CLIPVisionModel, CLIPEncoderLayer, CLIPAttention

from ...tome.merge import bipartite_soft_matching, merge_source, merge_wavg
from ...tome.utils import parse_r


def compute_local_affinity(image_features: torch.Tensor, window_size: int = 3):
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
    cos_sim = (cos_sim + 1) / 2
    # valid-neighbor mask (exclude padded positions)
    mask = image_features.new_ones((B, 1, H, W))
    mask = unfold(mask).view(B, window_size, window_size, H, W) # (B, window_size, window_size, H, W)
    # average over valid neighbors only
    valid_count = mask.sum(dim=(1, 2)).clamp_min(1.0)  # (B, H, W)
    affinity = (cos_sim * mask).sum(dim=(1, 2)) / valid_count  # (B, H, W)
    return affinity


def select_anchors(
    cost: torch.Tensor,
    K: int,
    scale: float = 1e6,
    return_indices: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """
    Select K cells per row and per column (total K*K) from an NxN grid,
    maximizing the sum of selected values.

    Constraints:
      - For every row i: exactly K selected
      - For every col j: exactly K selected

    Returns:
      - mask: (N,N) bool tensor where True indicates selected
      - optionally (row_idx, col_idx) of selected entries

    Notes:
      - Uses networkx min_cost_flow on a standard transportation/min-cost flow formulation.
      - We convert float weights to integer costs via rounding of (-grid * scale).
        Increase `scale` if you need tighter float fidelity.
    """
    if cost.dim() != 2 or cost.size(0) != cost.size(1):
        raise ValueError(f"cost must be NxN, got {tuple(cost.shape)}")
    N = cost.size(0)
    if not (0 <= K <= N):
        raise ValueError(f"K must be in [0, N], got K={K}, N={N}")
    if K == 0:
        mask = cost.new_zeros((N, N), dtype=torch.bool)
        return (mask, (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))) if return_indices else mask
    if K == N:
        mask = cost.new_ones((N, N), dtype=torch.bool)
        if return_indices:
            r = torch.arange(N).repeat_interleave(N)
            c = torch.arange(N).repeat(N)
            return mask, (r.to(mask.device), c.to(mask.device))
        return mask

    # Convert to integer costs (minimize cost == maximize grid)
    cost_cpu = cost.detach().to(torch.float64).cpu()
    if not math.isfinite(float(scale)) or scale <= 0:
        raise ValueError("scale must be a positive finite number")
    cost_cpu = torch.round(cost_cpu * scale).to(torch.int64)  # (N,N) integer costs

    # Build min-cost flow network:
    # s -> row_i (cap K, cost 0)
    # row_i -> col_j (cap 1, cost cost[i,j])
    # col_j -> t (cap K, cost 0)
    # demands: s supplies N*K, t demands N*K
    G = nx.DiGraph()

    s = "s"
    t = "t"
    total = int(N * K)

    G.add_node(s, demand=-total)
    G.add_node(t, demand=+total)

    # Row/col nodes
    row_nodes = [f"r{i}" for i in range(N)]
    col_nodes = [f"c{j}" for j in range(N)]
    for rn in row_nodes:
        G.add_node(rn, demand=0)
        G.add_edge(s, rn, capacity=K, weight=0)

    for cn in col_nodes:
        G.add_node(cn, demand=0)
        G.add_edge(cn, t, capacity=K, weight=0)

    # Dense bipartite edges (N^2)
    # capacity=1 ensures a cell chosen at most once
    for i in range(N):
        ri = row_nodes[i]
        # small micro-optimization: pull row as python list
        row_cost = cost_cpu[i].tolist()
        for j in range(N):
            G.add_edge(ri, col_nodes[j], capacity=1, weight=int(row_cost[j]))

    # Solve min-cost flow
    flow = nx.min_cost_flow(G)  # dict-of-dict: flow[u][v] = amount

    # Decode selection from row->col edges with flow==1
    mask = cost.new_zeros((N, N), dtype=torch.bool)
    sel_r = []
    sel_c = []
    for i in range(N):
        ri = row_nodes[i]
        fdict = flow[ri]
        for j in range(N):
            cj = col_nodes[j]
            if fdict.get(cj, 0) == 1:
                mask[i, j] = True
                sel_r.append(i)
                sel_c.append(j)

    if return_indices:
        r_idx = torch.tensor(sel_r, dtype=torch.long, device=cost.device)
        c_idx = torch.tensor(sel_c, dtype=torch.long, device=cost.device)
        return mask, (r_idx, c_idx)
    
    return mask


class ToMeCLIPEncoderLayer(CLIPEncoderLayer):
    """
    Modifications:
     - Apply ToMe between the attention and mlp blocks
     - Compute and propogate token size and potentially the token sources.
    """

    def _split_tokens(self, x):
        nprefix = int(self._tome_info['class_token']) + int(self._tome_info['distill_token'])
        prefix_tokens = x[:, :nprefix, :]
        spatial_tokens = x[:, nprefix:, :]
        return prefix_tokens, spatial_tokens
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        causal_attention_mask: torch.Tensor,
        output_attentions: Optional[bool] = False,
    ) -> Tuple[torch.FloatTensor]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
                `(config.encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """
        # Note: this is copied from transformers.models.clip.modeling_clip.CLIPEncoderLayer.forward with modifications.
        attn_size = self._tome_info["size"] if self._tome_info["prop_attn"] else None
        
        residual = hidden_states

        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, attn_weights, metric = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            causal_attention_mask=causal_attention_mask,
            output_attentions=output_attentions,
            size=attn_size,
        )
        hidden_states = residual + hidden_states

        # Note: ToMe is applied here
        r = self._tome_info["r"].pop(0)
        if r > 0:
            # apply merging to region tokens
            merge, _ = bipartite_soft_matching(
                metric,
                r,
                self._tome_info["nanchors"],
                self._tome_info["class_token"],
                self._tome_info["distill_token"],
            )
            if self._tome_info["trace_source"]:
                self._tome_info["source"] = merge_source(
                    merge, hidden_states, self._tome_info["source"]
                )
            hidden_states, self._tome_info["size"] = merge_wavg(merge, hidden_states, self._tome_info["size"])

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        return outputs


class ToMeCLIPEncoderFirstLayer(ToMeCLIPEncoderLayer):

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        causal_attention_mask: torch.Tensor,
        output_attentions: Optional[bool] = False,
    ) -> Tuple[torch.FloatTensor]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
                `(config.encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """
        # compute patch density and select least dense tokens as anchors
        prefix_tokens, spatial_tokens = self._split_tokens(hidden_states)
        bsz, seq_len, dim = spatial_tokens.shape
        spatial_tokens = spatial_tokens.view(bsz, int(seq_len**0.5), int(seq_len**0.5), dim)
        affinity = compute_local_affinity(spatial_tokens)
        # select anchors based on density
        masks = torch.stack([select_anchors(affinity[i], K=10, return_indices=False) for i in range(bsz)], dim=0)
        # reorder spatial_tokens to put anchors in the front
        anchors = spatial_tokens[masks].view(bsz, -1, dim)
        non_anchors = spatial_tokens[~masks].view(bsz, -1, dim)
        spatial_tokens = torch.cat([anchors, non_anchors], dim=1)
        hidden_states = torch.cat([prefix_tokens, spatial_tokens], dim=1)
        return super().forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            causal_attention_mask=causal_attention_mask,
            output_attentions=output_attentions,
        )


class ToMeCLIPAttention(CLIPAttention):
    """
    Modifications:
     - Apply proportional attention
     - Return the mean of k over heads from attention
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        causal_attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = False,
        size: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        """Input shape: Batch x Time x Channel"""
        # Note: this is copied from transformers.models.clip.modeling_clip.CLIPAttention.forward with modifications.

        bsz, tgt_len, embed_dim = hidden_states.size()

        # get query proj
        query_states = self.q_proj(hidden_states) * self.scale
        key_states = self._shape(self.k_proj(hidden_states), -1, bsz) # bsz, nheads, seq_len, head_dim
        value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key_states = key_states.view(*proj_shape) # bsz * nheads, seq_len, head_dim
        value_states = value_states.view(*proj_shape)

        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))

        # Apply proportional attention
        if size is not None:
            raw_shape = attn_weights.shape
            new_shape = (bsz, self.num_heads) + raw_shape[1:]
            attn_weights = (attn_weights.view(new_shape) + size.log()[:, None, None, :, 0]).view(raw_shape)

        if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz * self.num_heads, tgt_len, src_len)}, but is"
                f" {attn_weights.size()}"
            )

        # apply the causal_attention_mask first
        if causal_attention_mask is not None:
            if causal_attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is"
                    f" {causal_attention_mask.size()}"
                )
            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + causal_attention_mask
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + attention_mask
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)

        if output_attentions:
            # this operation is a bit akward, but it's required to
            # make sure that attn_weights keeps its gradient.
            # In order to do so, attn_weights have to reshaped
            # twice and have to be reused in the following
            attn_weights_reshaped = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights_reshaped.view(bsz * self.num_heads, tgt_len, src_len)
        else:
            attn_weights_reshaped = None

        attn_probs = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)

        attn_output = torch.bmm(attn_probs, value_states)

        if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, tgt_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, tgt_len, embed_dim)

        attn_output = self.out_proj(attn_output)

        # Return k as well here
        # bsz * nheads, seq_len, head_dim -> bsz, nheads, seq_len, head_dim
        key_states = key_states.view(bsz, self.num_heads, -1, self.head_dim)
        return attn_output, attn_weights_reshaped, key_states.mean(1)


def make_tome_class(transformer_class):
    class ToMeCLIPVisionModel(transformer_class):
        """
        Modifications:
        - Initialize r, token size, and token sources.
        """

        def forward(self, *args, **kwdargs) -> torch.Tensor:
            self._tome_info["r"] = parse_r(len(self.vision_model.encoder.layers), self.r)
            self._tome_info["size"] = None
            self._tome_info["source"] = None

            return super().forward(*args, **kwdargs)

    return ToMeCLIPVisionModel


def apply_patch(
    model: CLIPVisionModel, trace_source: bool = False, prop_attn: bool = True,
    nanchors: int = None,
):
    """
    Applies ToMe to this transformer. Afterward, set r using model.r.

    If you want to know the source of each token (e.g., for visualization), set trace_source = true.
    The sources will be available at model._tome_info["source"] afterward.

    For proportional attention, set prop_attn to True. This is only necessary when evaluating models off
    the shelf. For trianing and for evaluating MAE models off the self set this to be False.
    """
    ToMeCLIPVisionModel = make_tome_class(model.__class__)

    model.__class__ = ToMeCLIPVisionModel
    model.r = 0
    model._tome_info = {
        "r": model.r,
        "size": None,
        "source": None,
        "trace_source": trace_source,
        "prop_attn": prop_attn,
        "class_token": True,
        "distill_token": False,
        "nanchors": nanchors,
    }

    if hasattr(model, "dist_token") and model.dist_token is not None:
        model._tome_info["distill_token"] = True

    for i, layer in enumerate(model.vision_model.encoder.layers):
        layer.__class__ = ToMeCLIPEncoderLayer if i > 0 else ToMeCLIPEncoderFirstLayer
        layer._tome_info = model._tome_info
        layer.self_attn.__class__ = ToMeCLIPAttention
        layer.self_attn._tome_info = model._tome_info