import math
import torch
from typing import Tuple


def apply_patch(
    model, loc: int, rh: int, rw: int, pad_token_count: int = 1, 
):
    class AvgPoolingWrapper(torch.nn.Module):
        def __init__(
            self, original_block, rh, rw, pad_token_count
        ):
            super().__init__()
            self.original_block = original_block
            self.rh = rh
            self.rw = rw
            self.pad_token_count = pad_token_count
            
        def forward(self, x, *args, **kwargs):
            bsz, seq_len, dim = x.shape
            height = width = math.isqrt(seq_len - pad_token_count)
            assert height * width == seq_len - pad_token_count
            patches = x[:, pad_token_count:, :].view(bsz, height, width, dim).permute(0, 3, 1, 2) # (B, D, H, W)
            h, w = height - self.rh, width - self.rw
            # apply pooling
            pooled = torch.nn.functional.adaptive_avg_pool2d(patches, (h, w))
            pooled = pooled.view(bsz, dim, h*w).permute(0, 2, 1) # (B, H*W, D)
            # concat the new centroids with the pad tokens and feed into the original block
            x = torch.cat((x[:, :self.pad_token_count, :], pooled), dim=1)
            return self.original_block(x, *args, **kwargs)
    
    blocks = model.vision_model.encoder.layers
    original_block = blocks[loc]
    blocks[loc] = AvgPoolingWrapper(original_block, rh, rw, pad_token_count)