"""Vertex-index interval watermarking for 3D triangle/polygon meshes."""

from .mesh import Mesh, load_mesh, save_mesh
from .watermark import WatermarkConfig, embed_watermark, extract_watermark, bit_error_rate

__all__ = [
    "Mesh",
    "load_mesh",
    "save_mesh",
    "WatermarkConfig",
    "embed_watermark",
    "extract_watermark",
    "bit_error_rate",
]
