import torch
from unittest.mock import patch
from typing import Tuple

from ...cume import cume
from ... import expedite


def cume_calc_init_centroid(images: torch.Tensor, num_spixels_width: int, num_spixels_height: int):
    bsz, dim, height, width = images.shape
    rh, rw = height - num_spixels_height, width - num_spixels_width
    cubist_merger = cume.CubistMerger()
    cubist_merger.init((height, width))
    flatten = images.permute(0, 2, 3, 1).view(bsz, height * width, dim)
    merged, source = cubist_merger.merge(flatten, rh, rw, return_source=True)
    merged = merged.transpose(-1, -2)
    label_map = source.transpose(-1, -2).argmax(-1)
    return merged, label_map


def apply_patch(
    model, loc: int, rh: int, rw: int, 
    hw: Tuple[int] = (24,24), pad_token_count: int = 1, 
    niters: int = 5, temperture: float = 0.01, window_size: int = 5
):
    class CuMeExpediteWrapper(torch.nn.Module):
        def __init__(
            self, original_block, rh, rw, hw, pad_token_count,
            niters, temperture, window_size
        ):
            super().__init__()
            self.original_block = original_block
            self.rh = rh
            self.rw = rw
            self.hw = hw
            self.pad_token_count = pad_token_count
            self.niters = niters
            self.temperture = temperture
            self.window_size = window_size
            
        def forward(self, x, *args, **kwargs):
            # use CuMe to get spatial-preserving reduced tokens
            # take the outputs from CuMe as the initial centroids
            # and apply Expedite to aggregate global information into the centroids
            with patch.object(expedite.clustering, 'calc_init_centroid', new=cume_calc_init_centroid):
                merged, labels = expedite.merge(
                    x[:, self.pad_token_count:, :].reshape(x.shape[0], self.hw[0], self.hw[1], -1),
                    num_spixels=tuple(s - rs for s, rs in zip(self.hw, (self.rh, self.rw))),
                    n_iters=self.niters, temperture=self.temperture, window_size=self.window_size
                )
                merged = merged.flatten(1, 2)
            x = torch.cat((x[:, :self.pad_token_count, :], merged), dim=1)
            return self.original_block(x, *args, **kwargs)
    
    blocks = model.vision_model.encoder.layers
    original_block = blocks[loc]
    blocks[loc] = CuMeExpediteWrapper(original_block, rh, rw, hw, pad_token_count, niters, temperture, window_size)