import math

import numpy as np

from ariadne_ros.scan_utils import to_base_frame


def test_mounting_offset_and_yaw():
    q = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))  # 90 degrees left
    assert np.allclose(to_base_frame([[1.0, 0.0]], (0.12, 0.0, 0.5), q), [[0.12, 1.0]])


def test_upside_down_scanner_mirrors_left_and_right():
    assert np.allclose(to_base_frame([[1.0, 2.0]], (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), [[1.0, -2.0]])
