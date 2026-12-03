"""Shared test helpers: synthetic FPV frames that look like the real play-mat."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulation.track import ROAD_HSV, SAND_HSV, hsv_to_bgr  # noqa: E402


def make_road_frame(center_shift: float = 0.0, width: int = 640, height: int = 360,
                    road_frac: float = 0.5, dashes: bool = True) -> np.ndarray:
    """A straight road in perspective. ``center_shift`` moves it right (+) / left (-)
    as a fraction of half the image width."""
    img = np.full((height, width, 3), hsv_to_bgr(SAND_HSV), np.uint8)
    img[: int(height * 0.48)] = (200, 215, 225)  # wall
    top_y = int(height * 0.5)
    cx_bottom = width / 2 * (1 + center_shift)
    cx_top = width / 2 * (1 + center_shift * 0.3)
    half_bottom = width * road_frac / 2
    half_top = half_bottom * 0.15
    poly = np.array([
        (cx_top - half_top, top_y), (cx_top + half_top, top_y),
        (cx_bottom + half_bottom, height), (cx_bottom - half_bottom, height),
    ], np.int32)
    cv2.fillPoly(img, [poly], hsv_to_bgr(ROAD_HSV))
    cv2.polylines(img, [poly], True, (235, 235, 235), 3)
    if dashes:
        for k in range(4):
            y0 = top_y + (height - top_y) * k / 4
            y1 = y0 + (height - top_y) / 8
            fx0, fx1 = (y0 - top_y) / (height - top_y), (y1 - top_y) / (height - top_y)
            x0 = cx_top + (cx_bottom - cx_top) * fx0
            x1 = cx_top + (cx_bottom - cx_top) * fx1
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (235, 235, 235), 4)
    return img


@pytest.fixture
def road_frame():
    return make_road_frame


@pytest.fixture
def out_dir(tmp_path):
    return str(tmp_path)
