# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# --------------------------------------------------------


from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers.models.clip.modeling_clip import CLIPVisionModel, CLIPEncoderLayer, CLIPAttention

from ...tome.merge import bipartite_soft_matching, merge_source, merge_wavg
from ...tome.utils import parse_r
from ...pixel_shuffle import pixel_shuffle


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

    def _parse_shuffled(self, shuffled, scale_factor=0.5, mode='concat'):
        if mode == 'concat':
            return shuffled
        bsz, seq_len, hidden_size = shuffled.shape
        shuffled = shuffled.view(bsz, seq_len, int(1 / scale_factor ** 2), -1)
        if mode == 'mean':
            shuffled = shuffled.mean(2)
        elif mode == 'max':
            shuffled = shuffled.max(2)[0]
        else:
            raise TypeError(f'Unexpected shuffle mode: {mode}')
        return shuffled
    
    def _shuffle(self, x, scale_factor=0.5, mode='concat'):
        extra_x, spatial_x = self._split_tokens(x)
        n, k, d = spatial_x.shape
        spatial_x = spatial_x.view(n, int(k * (scale_factor ** 2)), int(d / (scale_factor ** 2)))
        spatial_x = self._parse_shuffled(spatial_x, scale_factor=scale_factor, mode=mode)
        return extra_x, spatial_x

    def _unshuffle(self, x, scale_factor=0.5, extra_tokens=None):
        n, k, d = x.shape
        x = x.view(n, int(k / (scale_factor ** 2)), int(d * (scale_factor ** 2)))
        if extra_tokens is not None:
            x = torch.cat([extra_tokens, x], dim=1)
        return x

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
            do_shuffle = self._tome_info['shuffle_factor'] < 1
            if do_shuffle:
                # apply pixel shuffle
                _, metric = self._shuffle(metric, scale_factor=self._tome_info['shuffle_factor'], mode='max')
                extra_hidden_states, hidden_states = self._shuffle(hidden_states, scale_factor=self._tome_info['shuffle_factor'])
                # update size from token-wise to region-wise to be aligned with pixel shuffle
                scale_factor = int(1 / self._tome_info['shuffle_factor'] ** 2)
                if self._tome_info["size"] is not None:
                    self._tome_info['size'] = self._tome_info['size'][:,1::scale_factor]
            # apply merging to region tokens
            merge, _ = bipartite_soft_matching(
                metric,
                r,
                (not do_shuffle) and self._tome_info["class_token"],
                (not do_shuffle) and self._tome_info["distill_token"],
            )
            if self._tome_info["trace_source"]:
                self._tome_info["source"] = merge_source(
                    merge, hidden_states, self._tome_info["source"]
                )
            hidden_states, self._tome_info["size"] = merge_wavg(merge, hidden_states, self._tome_info["size"])
            if do_shuffle:
                # apply pixel unshuffle
                hidden_states = self._unshuffle(hidden_states, extra_tokens=extra_hidden_states, scale_factor=self._tome_info['shuffle_factor'])
                # re-format size from region-wise to token-wise
                #  to align with the pixel unshuffle
                bsz, seq_len, _ = self._tome_info['size'].shape
                self._tome_info['size'] = self._tome_info['size'].repeat(1, 1, scale_factor)
                self._tome_info['size'] = self._tome_info['size'].view(bsz, seq_len * scale_factor, 1)
                # placeholder size for class token
                class_token_size = self._tome_info['size'].new_ones((bsz, 1, 1))
                self._tome_info['size'] = torch.cat([class_token_size, self._tome_info['size']], dim=1)
                
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        return outputs


class ToMeCLIPEncoderFirstLayer(ToMeCLIPEncoderLayer):

    def _shuffle(self, x, scale_factor=0.5, mode='concat'):
        extra_tokens, spatial_tokens = self._split_tokens(x)
        spatial_tokens = pixel_shuffle(spatial_tokens, scale_factor=scale_factor)
        bsz, w, h, d = spatial_tokens.shape
        spatial_tokens = spatial_tokens.view(bsz, w * h, d)
        spatial_tokens = self._parse_shuffled(spatial_tokens, scale_factor=scale_factor, mode=mode)
        return extra_tokens, spatial_tokens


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
    model: CLIPVisionModel, trace_source: bool = True, prop_attn: bool = True,
    shuffle_factor: float = 1.0,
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
        "shuffle_factor": shuffle_factor,
    }

    if hasattr(model, "dist_token") and model.dist_token is not None:
        model._tome_info["distill_token"] = True

    for i, layer in enumerate(model.vision_model.encoder.layers):
        layer.__class__ = ToMeCLIPEncoderLayer if i > 0 else ToMeCLIPEncoderFirstLayer
        layer._tome_info = model._tome_info
        layer.self_attn.__class__ = ToMeCLIPAttention
        layer.self_attn._tome_info = model._tome_info