# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------

from .timm import apply_patch as timm
from .hf_clip import apply_patch as hf_clip

__all__ = ["timm", "hf_clip"]
