# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# --------------------------------------------------------


import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers.models.clip.modeling_clip import CLIPVisionModel, CLIPEncoderLayer, CLIPAttention

from ..merge import bipartite_soft_matching
from ...tome.merge import merge_source, merge_wavg
from ...tome.utils import parse_r


class ToMeCLIPEncoderLayer(CLIPEncoderLayer):
    """
    Modifications:
     - Apply ToMe between the attention and mlp blocks
     - Compute and propogate token size and potentially the token sources.
    """

    def _apply_tome(self, r, metric, hidden_states, **tome_info):
        merge, _ = bipartite_soft_matching(
            metric,
            r,
            tome_info.get('class_token', False),
            tome_info.get('distill_token', False),
        )
        source = tome_info.get('source', None)
        if tome_info.get("trace_source", False):
            source = merge_source(merge, hidden_states, source)
        raw_size = tome_info.get('size', None)
        hidden_states, size = merge_wavg(merge, hidden_states, raw_size)
        metric, _ = merge_wavg(merge, metric, raw_size)
        return hidden_states, size, source, metric

    def _apply_tome2d(self, r, metric, hidden_states, **tome_info):
        bsz, seq_len, dim = hidden_states.shape
        nprefix = int(tome_info.get('class_token', False)) + int(tome_info.get('distill_token', False))

        trace_source = tome_info.pop("trace_source", False)
        size, source = tome_info.pop('size', None), tome_info.pop('source', None)
        if seq_len <= nprefix:
            return hidden_states, size, source, metric

        npatches = seq_len - nprefix
        h = w = math.isqrt(npatches)
        assert h * w == npatches, "ToMe2D can only be applied when the non-prefix tokens form a square"
        
        if size is None:
            size = torch.ones_like(hidden_states[..., 0, None])

        if trace_source and source is None:
            source = torch.eye(seq_len, device=hidden_states.device, dtype=hidden_states.dtype)[None, ...].expand(bsz, seq_len, seq_len)
        source_dim = source.shape[-1] if trace_source else None

        prefix_hidden = hidden_states[:, :nprefix, :]
        spatial_hidden = hidden_states[:, nprefix:, :]
        spatial_metric = metric[:, nprefix:, :]

        prefix_size = size[:, :nprefix, :]
        spatial_size = size[:, nprefix:, :]

        prefix_source = None
        spatial_source = None
        if trace_source:
            prefix_source = source[:, :nprefix, :]
            spatial_source = source[:, nprefix:, :]

        row_r = min(r // 2, w // 2)
        col_r = min(r // 2, h // 2)

        row_hidden = spatial_hidden.reshape(bsz * h, w, dim)
        row_metric = spatial_metric.reshape(bsz * h, w, -1)
        row_size = spatial_size.reshape(bsz * h, w, 1)

        row_source = None
        if trace_source:
            row_source = spatial_source.reshape(bsz, h, w, source_dim).reshape(bsz * h, w, source_dim)

        # since ToMe will be applied to spatial tokens only
        # we set class_token and distill_token to be False here
        tome_info.update({'class_token': False, 'distill_token': False})
        if row_r > 0:
            row_hidden, row_size, row_source, row_metric = self._apply_tome(
                row_r, row_metric, row_hidden, 
                size=row_size, source=row_source, trace_source=trace_source, 
                **tome_info
            )
            
        # reshape row-major tensors back to 2d
        row_w = row_hidden.shape[1]
        row_hidden = row_hidden.reshape(bsz, h, row_w, dim)
        row_metric = row_metric.reshape(bsz, h, row_w, -1)
        row_size = row_size.reshape(bsz, h, row_w, 1)
        if trace_source:
            row_source = row_source.reshape(bsz, h, row_w, source_dim)

        # apply column-wise tome
        if col_r > 0:
            # convert to column-major tensors
            col_hidden = row_hidden.permute(0, 2, 1, 3).reshape(bsz * row_w, h, dim)
            col_metric = row_metric.permute(0, 2, 1, 3).reshape(bsz * row_w, h, -1)
            col_size = row_size.permute(0, 2, 1, 3).reshape(bsz * row_w, h, 1)
            col_source = None
            if trace_source:
                col_source = row_source.permute(0, 2, 1, 3).reshape(bsz * row_w, h, source_dim)
            
            # apply ToMe on columns
            col_hidden, col_size, col_source, col_metric = self._apply_tome(
                col_r, col_metric, col_hidden, 
                size=col_size, source=col_source, trace_source=trace_source, 
                **tome_info
            )

            # recover to row-major tensors
            col_h = col_hidden.shape[1]
            col_hidden = col_hidden.reshape(bsz, row_w, col_h, dim).permute(0, 2, 1, 3).reshape(bsz, row_w * col_h, dim)
            col_size = col_size.reshape(bsz, row_w, col_h, 1).permute(0, 2, 1, 3).reshape(bsz, row_w * col_h, 1)
            col_metric = col_metric.reshape(bsz, row_w, col_h, -1).permute(0, 2, 1, 3).reshape(bsz, row_w * col_h, -1)
            if trace_source:
                col_source = col_source.reshape(bsz, row_w, col_h, source_dim).permute(0, 2, 1, 3).reshape(bsz, row_w * col_h, source_dim)

            final_hidden = col_hidden
            final_size = col_size
            final_source = col_source if trace_source else None
            final_metric = col_metric
        else:
            final_hidden = row_hidden.reshape(bsz, -1, dim)
            final_size = row_size.reshape(bsz, -1, 1)
            final_source = row_source.reshape(bsz, -1, source_dim) if trace_source else None
            final_metric = row_metric.reshape(bsz, -1, row_metric.shape[-1])

        hidden_states = torch.cat([prefix_hidden, final_hidden], dim=1)
        size = torch.cat([prefix_size, final_size], dim=1)

        if trace_source:
            source = torch.cat([prefix_source, final_source], dim=1)

        return hidden_states, size, source, final_metric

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
        global_r = self._tome_info.pop('r')
        r = global_r.pop(0)
        if r > 0:
            hidden_states, self._tome_info['size'], self._tome_info['source'], _ = \
                self._apply_tome2d(r, metric, hidden_states, **self._tome_info)
        self._tome_info['r'] = global_r

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        return outputs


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
    model: CLIPVisionModel, trace_source: bool = False, prop_attn: bool = True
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
    }

    if hasattr(model, "dist_token") and model.dist_token is not None:
        model._tome_info["distill_token"] = True

    for module in model.modules():
        if isinstance(module, CLIPEncoderLayer):
            module.__class__ = ToMeCLIPEncoderLayer
            module._tome_info = model._tome_info
        elif isinstance(module, CLIPAttention):
            module.__class__ = ToMeCLIPAttention
