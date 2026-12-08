import numpy as np

from ariadne_ros.image_utils import area_resize, image_to_array, to_vo_input


def test_bgr_decode_and_resize():
    img = np.zeros((480, 640, 3), np.uint8)
    img[..., 0] = 10  # B
    img[..., 2] = 200  # R
    arr = image_to_array("bgr8", 480, 640, 640 * 3, img.tobytes())
    assert arr[0, 0, 0] == 200 and arr[0, 0, 2] == 10
    x = to_vo_input("rgb", arr)
    assert x.shape == (3, 48, 64) and abs(x[0].mean() - 200 / 255) < 1e-6


def test_depth_32f_with_nan_and_16u_mm():
    d = np.full((96, 128), 2.0, np.float32)
    d[0, 0] = np.nan
    arr = image_to_array("32FC1", 96, 128, 128 * 4, d.tobytes())
    x = to_vo_input("depth", arr)
    assert x.shape == (1, 48, 64) and np.isfinite(x).all()
    mm = np.full((96, 128), 1500, np.uint16)
    x = to_vo_input("depth", image_to_array("16UC1", 96, 128, 256, mm.tobytes()))
    assert np.allclose(x, 1.5)


def test_thermal_l16_kelvin():
    k = np.full((240, 320), int(293.0 / 0.01), np.uint16)
    x = to_vo_input("thermal", image_to_array("L16", 240, 320, 640, k.tobytes()))
    assert np.allclose(x, (293 - 253) / 80, atol=1e-3)


def test_area_resize_upsamples():
    assert area_resize(np.ones((10, 10, 1)), 48, 64).shape == (48, 64, 1)
