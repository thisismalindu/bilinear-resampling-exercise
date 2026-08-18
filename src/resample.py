"""Nearest-neighbour and bilinear image resampling implemented with NumPy."""

from __future__ import annotations

import numpy as np


def _output_to_input_coordinates(input_size: int, output_size: int) -> np.ndarray:
    """Map an output axis to input coordinates while aligning both endpoints."""
    if output_size < 1:
        raise ValueError("Output dimensions must be positive.")
    if output_size == 1:
        return np.array([0.0])
    return np.linspace(0, input_size - 1, output_size)


def nearest_neighbour(image: np.ndarray, output_height: int, output_width: int) -> np.ndarray:
    """Resize an HxWxC image by choosing the closest source pixel."""
    height, width = image.shape[:2]
    y = np.rint(_output_to_input_coordinates(height, output_height)).astype(int)
    x = np.rint(_output_to_input_coordinates(width, output_width)).astype(int)
    return image[y[:, None], x[None, :]]


def bilinear(image: np.ndarray, output_height: int, output_width: int) -> np.ndarray:
    """Resize an HxWxC image by bilinear interpolation over four neighbours."""
    height, width = image.shape[:2]
    y = _output_to_input_coordinates(height, output_height)
    x = _output_to_input_coordinates(width, output_width)

    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, height - 1)
    x1 = np.minimum(x0 + 1, width - 1)
    dy = (y - y0)[:, None, None]
    dx = (x - x0)[None, :, None]

    source = image.astype(np.float64)
    top_left = source[y0[:, None], x0[None, :]]
    top_right = source[y0[:, None], x1[None, :]]
    bottom_left = source[y1[:, None], x0[None, :]]
    bottom_right = source[y1[:, None], x1[None, :]]

    top = top_left * (1 - dx) + top_right * dx
    bottom = bottom_left * (1 - dx) + bottom_right * dx
    return np.clip(np.rint(top * (1 - dy) + bottom * dy), 0, 255).astype(np.uint8)
