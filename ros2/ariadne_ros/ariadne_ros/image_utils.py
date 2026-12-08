"""sensor_msgs/Image -> numpy without cv_bridge, plus area downsampling to the VO input size.

Kept free of rclpy so it can be unit-tested anywhere.
"""

from __future__ import annotations

import numpy as np

_DTYPES = {
    "rgb8": (np.uint8, 3),
    "bgr8": (np.uint8, 3),
    "rgba8": (np.uint8, 4),
    "bgra8": (np.uint8, 4),
    "mono8": (np.uint8, 1),
    "mono16": (np.uint16, 1),
    "16UC1": (np.uint16, 1),
    "L16": (np.uint16, 1),
    "32FC1": (np.float32, 1),
}


def image_to_array(encoding: str, height: int, width: int, step: int, data: bytes, big_endian: bool = False):
    """Return (H, W, C) array in the message's native type."""
    if encoding not in _DTYPES:
        raise ValueError(f"unsupported encoding {encoding!r}")
    dt, ch = _DTYPES[encoding]
    dt = np.dtype(dt).newbyteorder(">" if big_endian else "<")
    row = np.frombuffer(bytes(data), dtype=np.uint8).reshape(height, step)
    px = row[:, : width * ch * dt.itemsize].copy().view(dt).reshape(height, width, ch)
    if encoding.startswith("bgr"):
        px = px[..., [2, 1, 0] + ([3] if ch == 4 else [])]
    return px.astype(dt.newbyteorder("="))


def area_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Average-pool resize (H, W, C) -> (out_h, out_w, C). Crops edges so the factors are integers."""
    h, w = img.shape[:2]
    fy, fx = max(1, h // out_h), max(1, w // out_w)
    ch, cw = out_h * fy, out_w * fx
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    if ch > h or cw > w:  # upsampling: nearest neighbour
        yi = (np.arange(out_h) * h / out_h).astype(int)
        xi = (np.arange(out_w) * w / out_w).astype(int)
        return img[yi][:, xi].astype(np.float32)
    c = img[y0:y0 + ch, x0:x0 + cw].astype(np.float32)
    return c.reshape(out_h, fy, out_w, fx, -1).mean(axis=(1, 3))


def to_vo_input(kind: str, img: np.ndarray, out_h: int = 48, out_w: int = 64,
                thermal_range_k: tuple[float, float] = (253.0, 333.0), thermal_resolution: float = 0.01) -> np.ndarray:
    """Convert a decoded image to the model's (C, H, W) float layout.

    rgb      -> [0, 1]
    depth    -> metres (32FC1 metres, or 16UC1 millimetres); NaN/inf -> 0 (invalid)
    thermal  -> [0, 1] from Kelvin (Gazebo L16 is Kelvin / resolution)
    """
    if kind == "rgb":
        x = area_resize(img[..., :3].astype(np.float32) / 255.0, out_h, out_w)
    elif kind == "depth":
        d = img.astype(np.float32)
        if img.dtype == np.uint16:
            d = d / 1000.0
        d[~np.isfinite(d)] = 0.0
        x = area_resize(d, out_h, out_w)
    elif kind == "thermal":
        t = img.astype(np.float32)
        if img.dtype == np.uint16:
            t = t * thermal_resolution
            lo, hi = thermal_range_k
            t = (t - lo) / (hi - lo)
        else:
            t = t / 255.0
        x = np.clip(area_resize(t, out_h, out_w), 0, 1)
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(x.transpose(2, 0, 1))
