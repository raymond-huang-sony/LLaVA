import os
import yaml
import torch
import torch.nn as nn

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig

from llava.model.token_reduction import tome, tome_shuffle, tome2d, cume, expedite, cume_expedite, anchored_cume, pooling, progressive_anchored_cume
from llava.model.token_reduction.pixel_shuffle import pixel_shuffle

class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')
        self.downsample_factor = getattr(args, 'mm_vision_downsample_factor', 1.)
        
        if not delay_load:
            self.load_model()
        elif getattr(args, 'unfreeze_mm_vision_tower', False):
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None, reduction_cfg=None, downsample_factor=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        # Load self.downsample_factor from config if available, otherwise use args
        if downsample_factor is not None:
            self.downsample_factor = downsample_factor
        elif hasattr(self.vision_tower.config, 'downsample_factor'):
            self.downsample_factor = self.vision_tower.config.downsample_factor
        print(f"Using downsample_factor={self.downsample_factor} for {self.vision_tower_name}")
        # Save downsample_factor to config for checkpoint persistence
        self.vision_tower.config.downsample_factor = self.downsample_factor
        self.vision_tower.requires_grad_(False)

        # parse reduction_cfg
        if isinstance(reduction_cfg, (str, os.PathLike)) and os.path.exists(reduction_cfg):
            with open(reduction_cfg, 'r', encoding='utf-8') as file:
                self.reduction_cfg = yaml.safe_load(file)
            # apply reduction
            if self.reduction_cfg.get('type', 'tome').lower() in ('tome', 'tome2d'):
                patch_fn = tome.patch.hf_clip if self.reduction_cfg['type'].lower() == 'tome' else tome2d.patch.hf_clip
                patch_fn(self.vision_tower)
                self.vision_tower.r = self.reduction_cfg.get('r', 1)
            elif self.reduction_cfg.get('type').lower() == 'tome_shuffle':
                tome_shuffle.patch.hf_clip(self.vision_tower, shuffle_factor=self.reduction_cfg.get('shuffle_factor', self.downsample_factor))
                assert self.downsample_factor == self.vision_tower._tome_info['shuffle_factor'], f"downsample_factor ({self.downsample_factor}) must be equal to shuffle_factor ({self.vision_tower._tome_info['shuffle_factor']}) when using shuffle_tome"
                # pixel shuffle will be applied in shuffle_tome
                self.vision_tower.r = self.reduction_cfg.get('r', 1)
            elif self.reduction_cfg.get('type').lower() == 'cume':
                cume.patch.hf_clip(self.vision_tower, loc=self.reduction_cfg['loc'], rh=self.reduction_cfg['rh'], rw=self.reduction_cfg['rw'])
            elif self.reduction_cfg.get('type').lower() == 'expedite':
                expedite.patch.hf_clip(self.vision_tower, num_clusters=self.reduction_cfg['num_clusters'], loc=self.reduction_cfg.get('loc', -1), niters=self.reduction_cfg.get('niters', 5), temperature=self.reduction_cfg.get('temperature', 0.01), window_size=self.reduction_cfg.get('window_size', 5), num_prefix_token=self.reduction_cfg.get('num_prefix_token', 1))
            elif self.reduction_cfg.get('type').lower() == 'cume_expedite':
                cume_expedite.patch.hf_clip(self.vision_tower, loc=self.reduction_cfg['loc'], rh=self.reduction_cfg['rh'], rw=self.reduction_cfg['rw'], niters=self.reduction_cfg.get('niters', 5), temperture=self.reduction_cfg.get('temperture', 0.01), window_size=self.reduction_cfg.get('window_size', 5))
            elif self.reduction_cfg.get('type').lower() == 'anchored_cume':
                anchored_cume.patch.hf_clip(self.vision_tower, loc=self.reduction_cfg['loc'], rh=self.reduction_cfg['rh'], rw=self.reduction_cfg['rw'], rbf_r=self.reduction_cfg.get('rbf_r', 5), rbf_w=self.reduction_cfg.get('rbf_w', 0.1), sinkhorn_iters=self.reduction_cfg.get('sinkhorn_iters', 3), sinkhorn_epsilon=self.reduction_cfg.get('sinkhorn_epsilon', 0.02), merge=self.reduction_cfg.get('merge', None), merge_window_size=self.reduction_cfg.get('merge_window_size', 5))
            elif self.reduction_cfg.get('type').lower() == 'pooling':
                pooling.patch.hf_clip(self.vision_tower, loc=self.reduction_cfg['loc'], rh=self.reduction_cfg['rh'], rw=self.reduction_cfg['rw'], pad_token_count=self.reduction_cfg.get('pad_token_count', 1))
            elif self.reduction_cfg.get('type').lower() == 'progressive_anchored_cume':
                progressive_anchored_cume.patch.hf_clip(self.vision_tower, rh=self.reduction_cfg['rh'], rw=self.reduction_cfg['rw'], rbf_r=self.reduction_cfg.get('rbf_r', 5), rbf_w=self.reduction_cfg.get('rbf_w', 0.1), sinkhorn_iters=self.reduction_cfg.get('sinkhorn_iters', 3), sinkhorn_epsilon=self.reduction_cfg.get('sinkhorn_epsilon', 0.02), window_size=self.reduction_cfg.get('window_size', 5))
                self.vision_tower.r = self.reduction_cfg.get('r', 1)
            else:
                raise TypeError(f'Unexpected reduction type: {self.reduction_cfg.get("type", "tome")}')

        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
        elif self.select_feature == 'cls_patch':
            image_features = image_features
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        return image_features

    @torch.no_grad()
    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_hidden_states=True)
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
        else:
            image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
            image_features = self.feature_select(image_forward_outs).to(images.dtype)

        # apply pixel shuffle
        if self.downsample_factor < 1:
            if getattr(self, 'reduction_cfg', None) and self.reduction_cfg.get('type', 'tome').lower() == 'tome_shuffle':
                # apply pixel shuffle if using tome_shuffle
                batch_size, seq_len, hidden_size = image_features.shape
                scale_factor = int(1 / self.vision_tower._tome_info['shuffle_factor'] ** 2)
                image_features = image_features.view(batch_size, seq_len // scale_factor, int(hidden_size * scale_factor))
            else:
                image_features = pixel_shuffle(image_features, scale_factor=self.downsample_factor)
                # flatten image_features to (batch_size, num_patches, hidden_size)
                batch_size, width, height, hidden_size = image_features.size()
                image_features = image_features.view(batch_size, width * height, hidden_size)
        
        return image_features

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return int(self.config.hidden_size / (self.downsample_factor ** 2))

    @property
    def num_patches_per_side(self):
        raise NotImplementedError('num_patches_per_side might not be valid when using token reduction')

    @property
    def num_patches(self):
        npatches = (self.config.image_size // self.config.patch_size) ** 2
        # take reduction into consideration
        if getattr(self, 'reduction_cfg', None):
            nlayers = len(self.vision_tower.vision_model.encoder.layers)
            select_layer = self.select_layer if self.select_layer >= 0 else nlayers + self.select_layer - 1
            if self.reduction_cfg.get('type', 'tome').lower() in ('tome', 'tome_shuffle'):
                npatches = npatches - int(sum(tome.utils.parse_r(nlayers, self.vision_tower.r)[:select_layer + 1]))
                if self.reduction_cfg.get('type').lower() == 'tome_shuffle':
                    npatches = int(npatches * (self.vision_tower._tome_info['shuffle_factor'] ** 2))
            elif self.reduction_cfg.get('type', 'tome').lower() == 'tome2d':
                for i, r in enumerate(tome.utils.parse_r(nlayers, self.vision_tower.r)[:select_layer + 1]):
                    assert r % 2 == 0, f"Only even reduction is supported in tome2d, but got r={r} at layer {i}"
                    npatches = int(((npatches ** 0.5) - r // 2) ** 2)
            elif self.reduction_cfg.get('type', 'tome').lower() in ('cume', 'cume_expedite', 'anchored_cume', 'pooling', 'progressive_anchored_cume'):
                rh, rw = self.reduction_cfg['rh'], self.reduction_cfg['rw']
                if self.reduction_cfg['loc'] <= select_layer:
                    npatches_per_side = int(npatches ** 0.5)
                    npatches = (npatches_per_side - rh) * (npatches_per_side - rw)
            elif self.reduction_cfg.get('type', 'tome').lower() == 'expedite':
                if self.reduction_cfg['loc'] <= select_layer:
                    npatches = self.reduction_cfg['num_clusters']
            else:
                raise TypeError(f'Unexpected reduction type: {self.reduction_cfg.get("type", "tome")}')
        # take pixel shuffle into consideration
        npatches = npatches // int(1 / self.downsample_factor ** 2)
        return npatches


class CLIPVisionTowerS2(CLIPVisionTower):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__(vision_tower, args, delay_load)

        self.s2_scales = getattr(args, 's2_scales', '336,672,1008')
        self.s2_scales = list(map(int, self.s2_scales.split(',')))
        self.s2_scales.sort()
        self.s2_split_size = self.s2_scales[0]
        self.s2_image_size = self.s2_scales[-1]

        try:
            from s2wrapper import forward as multiscale_forward
        except ImportError:
            raise ImportError('Package s2wrapper not found! Please install by running: \npip install git+https://github.com/bfshi/scaling_on_scales.git')
        self.multiscale_forward = multiscale_forward

        # change resize/crop size in preprocessing to the largest image size in s2_scale
        if not delay_load or getattr(args, 'unfreeze_mm_vision_tower', False):
            self.image_processor.size['shortest_edge'] = self.s2_image_size
            self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)

        self.vision_tower.requires_grad_(False)

        self.image_processor.size['shortest_edge'] = self.s2_image_size
        self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

        self.is_loaded = True

    @torch.no_grad()
    def forward_feature(self, images):
        image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
        image_features = self.feature_select(image_forward_outs).to(images.dtype)
        return image_features

    @torch.no_grad()
    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_feature = self.multiscale_forward(self.forward_feature, image.unsqueeze(0), img_sizes=self.s2_scales, max_split_size=self.s2_split_size)
                image_features.append(image_feature)
        else:
            image_features = self.multiscale_forward(self.forward_feature, images, img_sizes=self.s2_scales, max_split_size=self.s2_split_size)

        return image_features

    @property
    def hidden_size(self):
        return self.config.hidden_size * len(self.s2_scales)
