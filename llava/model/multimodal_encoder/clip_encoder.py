import os
import yaml
import torch
import torch.nn as nn

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig

from llava.model.token_reduction import tome


def pixel_shuffle(vision_features: torch.Tensor, scale_factor: float = 0.5):
    """Perform pixel shuffle downsampling on vision features.

    Args:
        vision_features (`torch.Tensor`):
            Input tensor of shape (batch_size, width, height, channels).
        scale_factor (`float`, *optional*, defaults to `0.5`):
            Factor by which to downsample. Default is 0.5, which halves the dimensions.

    Returns:
        vision_features (`torch.Tensor`):
            Downsampled tensor of shape (batch_size, height*scale_factor, width*scale_factor, channels/(scale_factor^2)).
    """
    batch_size, *feature_size, channels = vision_features.size()
    if len(feature_size) == 2:
        width, height = feature_size
    elif len(feature_size) == 1:
        width = height = int(feature_size[0] ** 0.5)
        vision_features = vision_features.view(batch_size, width, height, channels)
    else:
        raise ValueError('Unexpected feature size: {}'.format(feature_size))
    
    if height % scale_factor != 0 or width % scale_factor != 0:
        raise ValueError(
            'Height and width must be divisible by scale_factor for proper downsampling.'
        )

    # Reshape to allow downsampling
    vision_features = vision_features.view(
        batch_size, width, int(height * scale_factor), int(channels / scale_factor)
    )
    # Permute dimensions to align downsampled axis correctly
    vision_features = vision_features.permute(0, 2, 1, 3).contiguous()

    # Reshape to achieve final downsampled dimensions
    vision_features = vision_features.view(
        batch_size,
        int(height * scale_factor),
        int(width * scale_factor),
        int(channels / (scale_factor**2)),
    )

    # Swap height and width back for proper orientation
    vision_features = vision_features.permute(0, 2, 1, 3).contiguous()

    return vision_features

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

    def load_model(self, device_map=None, reduction_cfg=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        # Load self.downsample_factor from config if available, otherwise use args
        if hasattr(self.vision_tower.config, 'downsample_factor'):
            self.downsample_factor = self.vision_tower.config.downsample_factor
        # Save downsample_factor to config for checkpoint persistence
        self.vision_tower.config.downsample_factor = self.downsample_factor
        self.vision_tower.requires_grad_(False)

        # parse reduction_cfg
        if isinstance(reduction_cfg, (str, os.PathLike)) and os.path.exists(reduction_cfg):
            with open(reduction_cfg, 'r', encoding='utf-8') as file:
                self.reduction_cfg = yaml.safe_load(file)
            # apply reduction
            if self.reduction_cfg.get('type', 'tome').lower() == 'tome':
                tome.patch.hf_clip(self.vision_tower)
                self.vision_tower.r = self.reduction_cfg.get('r', 4)
            else:
                raise ValueError(f'Unexpected reduction type: {self.reduction_cfg.get("type", "tome")}')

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
        
        # apply pixel shuffle if downsample_factor is less than 1
        if self.downsample_factor < 1:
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
        # take pixel shuffle into consideration
        npatches = npatches // int(1 / self.downsample_factor ** 2)
        # take reduction into consideration
        if self.reduction_cfg:
            import pdb;pdb.set_trace()
            if self.reduction_cfg.get('type', 'tome').lower() == 'tome':
                nlayers = len(self.vision_tower.vision_model.encoder.layers)
                select_layer = self.select_layer if self.select_layer >= 0 else nlayers + self.select_layer + 1
                npatches = npatches - int(sum(tome.utils.parse_r(nlayers, self.vision_tower.r)[:select_layer]))
            else:
                raise ValueError(f'Unexpected reduction type: {self.reduction_cfg.get("type", "tome")}')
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
