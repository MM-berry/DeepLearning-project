from __future__ import annotations

from torch import Tensor, nn

from .cbam import CBAM


class P3AttentionWrapper(nn.Module):
    """Keeps a YOLO layer index stable while attaching CBAM after its output."""
    def __init__(self, wrapped: nn.Module, reduction: int, spatial_kernel: int) -> None:
        super().__init__()
        self.wrapped = wrapped
        channels = infer_output_channels(wrapped)
        self.attention = CBAM(channels, reduction=reduction, spatial_kernel=spatial_kernel)
        # Ultralytics' graph runner expects metadata on every layer.
        for attr in ("i", "f", "type", "np"):
            if hasattr(wrapped, attr):
                setattr(self, attr, getattr(wrapped, attr))

    def forward(self, x: Tensor) -> Tensor:
        return self.attention(self.wrapped(x))


def infer_output_channels(module: nn.Module) -> int:
    """Find the output channel count for normal YOLO Conv/C2f blocks."""
    for attr in ("c2", "out_channels"):
        value = getattr(module, attr, None)
        if isinstance(value, int):
            return value
    for child in reversed(list(module.modules())):
        if isinstance(child, nn.Conv2d):
            return child.out_channels
    raise ValueError(f"Cannot infer output channels from {module.__class__.__name__}")


def add_p3_cbam(yolo, layer_index: int = 15, reduction: int = 16, spatial_kernel: int = 7):
    """Replace YOLOv8 P3 fusion layer by an equivalent layer followed by CBAM.

    The default index 15 is correct for standard Ultralytics YOLOv8 detection
    configurations. Run scripts/inspect_model.py whenever the base model changes.
    """
    graph = yolo.model.model
    if not 0 <= layer_index < len(graph):
        raise IndexError(f"P3 layer {layer_index} is outside graph of {len(graph)} layers")
    current = graph[layer_index]
    if isinstance(current, P3AttentionWrapper):
        return yolo
    graph[layer_index] = P3AttentionWrapper(current, reduction, spatial_kernel)
    return yolo

