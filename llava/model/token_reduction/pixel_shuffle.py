import torch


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


def pixel_unshuffle(vision_features: torch.Tensor, scale_factor: float = 0.5):
    """Perform pixel unshuffle upsampling on vision features.

    Args:
        vision_features (`torch.Tensor`):
            Input tensor of shape (batch_size, width, height, channels).
        scale_factor (`float`, *optional*, defaults to `0.5`):
            Factor by which to upsample. Default is 0.5, which doubles the dimensions.

    Returns:
        vision_features (`torch.Tensor`):
            Upsampled tensor of shape (batch_size, height/scale_factor, width/scale_factor, channels*(scale_factor^2)).
    """
    batch_size, *feature_size, channels = vision_features.size()
    if len(feature_size) == 2:
        width, height = feature_size
    elif len(feature_size) == 1:
        width = height = int(feature_size[0] ** 0.5)
        vision_features = vision_features.view(batch_size, width, height, channels)
    else:
        raise ValueError('Unexpected feature size: {}'.format(feature_size))

    # Reshape to allow upsampling
    vision_features = vision_features.view(
        batch_size,
        int(width / scale_factor),
        int(height / scale_factor),
        int(channels * (scale_factor**2)),
    )
    # Permute dimensions to align upsampled axis correctly
    vision_features = vision_features.permute(0, 2, 1, 3).contiguous()

    # Reshape to achieve final upsampled dimensions
    vision_features = vision_features.view(
        batch_size,
        int(height / scale_factor),
        int(width / scale_factor),
        int(channels * (scale_factor**2)),
    )

    # Swap height and width back for proper orientation
    vision_features = vision_features.permute(0, 2, 1, 3).contiguous()

    return vision_features