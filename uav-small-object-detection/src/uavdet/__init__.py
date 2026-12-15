"""Reproducible UAV small-object detection experiment utilities."""

from .cbam import CBAM
from .modeling import add_p3_cbam

__all__ = ["CBAM", "add_p3_cbam"]

