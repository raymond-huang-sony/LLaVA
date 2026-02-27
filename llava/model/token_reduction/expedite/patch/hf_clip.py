import torch

from ..clustering import merge

def apply_patch(
    model, num_clusters: int, loc: int = -1, niters: int = 5, 
    temperature: float = 0.01, window_size: int = 5,
    num_prefix_token: int = 1,
):

    class ExpediteWrapper(torch.nn.Module):
        
        def __init__(self, original_block):
            super().__init__()
            self.original_block = original_block
            self.num_clusters = num_clusters
            self.loc = loc
            self.niters = niters
            self.temperature = temperature
            self.window_size = window_size
            self.num_prefix_token = num_prefix_token
            
        def forward(self, x, *args, **kwargs):
            # separate prefix and spatial tokens
            prefix_tokens = x[:, :self.num_prefix_token, :]
            spatial_tokens = x[:, self.num_prefix_token:, :]
            # reshape spatial tokens to 2d
            b, n, c = spatial_tokens.shape
            h = w = int(n**0.5)
            assert h * w == n, "The number of spatial tokens should be squared"
            spatial_tokens = spatial_tokens.reshape(b, h, w, c)
            # clustering
            merged, _ = merge(spatial_tokens, num_spixels=self.num_clusters, n_iters=self.niters, temperture=self.temperature, window_size=self.window_size)
            # reshape merged tokens to 1d
            merged = merged.reshape(b, -1, c)
            x = torch.cat((prefix_tokens, merged), dim=1)
            return self.original_block(x, *args, **kwargs)
    
    blocks = model.vision_model.encoder.layers
    original_block = blocks[loc]
    blocks[loc] = ExpediteWrapper(original_block)