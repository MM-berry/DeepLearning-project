import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uavdet.cbam import CBAM


def test_cbam_preserves_shape_and_gradient():
    x = torch.randn(2, 32, 80, 80, requires_grad=True)
    y = CBAM(32, reduction=16, spatial_kernel=7)(x)
    assert y.shape == x.shape
    y.mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

