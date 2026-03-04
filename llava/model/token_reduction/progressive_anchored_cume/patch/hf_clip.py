import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.clip.modeling_clip import CLIPVisionModel, CLIPEncoderLayer, CLIPAttention

from ...tome.merge import merge_source, merge_wavg
from ...tome.utils import parse_r
from ...anchored_cume.anchor import compute_local_density, compute_spatial_distance_rbf, init_centroid_loc, sinkhorn_knopp
from ..merge import mask_soft_matching


class ToMeCLIPEncoderLayer(CLIPEncoderLayer):
    """
    Modifications:
     - Apply ToMe between the attention and mlp blocks
     - Compute and propogate token size and potentially the token sources.
    """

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
            merge = mask_soft_matching(
                metric,
                self._tome_info['token2cluster'],
                r,
                self._tome_info["class_token"],
                self._tome_info["distill_token"],
            )
            if self._tome_info["trace_source"]:
                self._tome_info["source"] = merge_source(
                    merge, hidden_states, self._tome_info["source"]
                )
            self._tome_info['token2cluster'] = merge(self._tome_info['token2cluster'], mode='amax')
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
    """
    Modifications:
     - Apply ToMe between the attention and mlp blocks
     - Compute and propogate token size and potentially the token sources.
    """

    def _tome_init(self, hidden_states: torch.Tensor):
        # get initial centroids
        device = hidden_states.device
        bsz, seq_len, dim = hidden_states.shape
        protected = int(self._tome_info['class_token']) + int(self._tome_info['distill_token'])
        height = width = math.isqrt(seq_len - protected)
        assert height * width == seq_len - protected
        hcenters, wcenters = height - self._tome_info['rh'], width - self._tome_info['rw']
        centers_ij = init_centroid_loc((height, width), (hcenters, wcenters)).to(device) # (K, K, 2)
        # compute spatial distance between each token and the cluster centers using RBF Gaussian kernel
        patches_ij = torch.stack(torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij'), dim=-1).to(device) # (H, W, 2)
        patches_ij = patches_ij.view(1, -1, 2) # (H*W, 2)
        centers_ij = centers_ij.view(-1, 1, 2) # (K*K, 2)
        rbf_dist = compute_spatial_distance_rbf(
            patches_ij, centers_ij, 
            r=self._tome_info['rbf_r'], w=self._tome_info['rbf_w']
        ) # (K*K, H*W)
        self._tome_info['rbf_dist'] = rbf_dist.unsqueeze(0) # (1, K*K, H*W)
        # compute adjacency mask for valid cluster-token pairs based on spatial distance
        window_size = self._tome_info['window_size']
        adj_mask = ((centers_ij - patches_ij).abs() < window_size // 2).all(-1) # (K*K, H*W)
        assert adj_mask.any(1).all(), f"Found invalid tokens with no nearby cluster centers in its local window of size {window_size}"
        self._tome_info['adj_mask'] = adj_mask.unsqueeze(0) # (1, K*K, H*W)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        causal_attention_mask: torch.Tensor,
        output_attentions: Optional[bool] = False,
    ) -> Tuple[torch.FloatTensor]:
        """Initialize source and target matrices for progressive anchored CuMe

        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
                `(config.encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """
        if not getattr(self, '_is_tome_init', False):
            self._tome_init(hidden_states)
            self._is_tome_init = True

        # compute local density
        bsz, seq_len, dim = hidden_states.shape
        protected = int(self._tome_info['class_token']) + int(self._tome_info['distill_token'])
        height = width = math.isqrt(seq_len - protected)
        assert height * width == seq_len - protected
        patches = hidden_states[:, protected:, :].view(bsz, height, width, dim)
        density = compute_local_density(patches)
        # combine rbf_dist and density as the affinity of each token to each cluster
        affinity = (self._tome_info['rbf_dist'].to(density.device) * 
                    density.view(bsz, -1).unsqueeze(1)) # (B, K*K, H*W)
        # update affinity with Sinkhorn-Knopp to get balanced assignment
        scores = sinkhorn_knopp(
            affinity, epsilon=self._tome_info['sinkhorn_epsilon'], iterations=self._tome_info['sinkhorn_iters']
        ) # (B, K*K, H*W)
        patches = patches.view(bsz, height*width, dim)
        # assign patches to clusters based on the highest affinity score
        centers = torch.bmm(scores, patches) # (B, K*K, D)
        # compute patch-to-centers cosine similarity
        similarity = F.cosine_similarity(centers.unsqueeze(2), patches.unsqueeze(1), dim=-1) # (B, K*K, H*W)
        # keep similarity only if a token is closed enough to a center
        similarity *= self._tome_info['adj_mask'].to(similarity.device)
        assigns = similarity.argmax(dim=1) # (B, H*W)
        # construct source and target matrix
        source = torch.zeros_like(scores) # (B, K*K, H*W)
        source = source.transpose(-2, -1).scatter(-1, assigns.unsqueeze(-1), 1).transpose(-2, -1) # (B, K*K, H*W)
        # add a placeholder for prefix token
        protected_source = source.new_zeros(source.shape[:2]).unsqueeze(2).repeat(1, 1, protected) # (B, K*K, protected)
        source = torch.cat([protected_source, source], dim=-1) # (B, K*K, protected+H*W)
        protected_source = source.new_zeros((source.shape[0], 1, seq_len)).repeat(1, protected, 1) # (B, protected, 1)
        source = torch.cat([protected_source, source], dim=1) # (B, protected+K*K, protected+H*W)
        self._tome_info['cluster2tokens'] = source
        self._tome_info['token2cluster'] = source.clone().transpose(-2, -1) # (B, protected+H*W, K*K)
        # feed results to the normal ToMeCLIPEncoderLayer forward function to do the rest of the work
        return super().forward(hidden_states, attention_mask, causal_attention_mask, output_attentions)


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
    rh: int = 12, rw: int = 12, 
    rbf_r: int = 5, rbf_w: float = 0.1,
    sinkhorn_iters: int = 3, sinkhorn_epsilon: float = 0.02,
    window_size: int = 5,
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
        'rh': rh,
        'rw': rw,
        'rbf_r': rbf_r,
        'rbf_w': rbf_w,
        'sinkhorn_iters': sinkhorn_iters,
        'sinkhorn_epsilon': sinkhorn_epsilon,
        'window_size': window_size,
    }

    for i, layer in enumerate(model.vision_model.encoder.layers):
        layer.__class__ = ToMeCLIPEncoderLayer if i > 0 else ToMeCLIPEncoderFirstLayer
        layer._tome_info = model._tome_info
        layer.self_attn.__class__ = ToMeCLIPAttention
        layer.self_attn._tome_info = model._tome_info