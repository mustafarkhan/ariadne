import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ariadne.render.world import Camera, make_tunnel, render  # noqa: E402
from ariadne.vo.data import synth_pairs, to_torch_batch  # noqa: E402
from ariadne.vo.losses import gaussian_nll, mirror_consistency  # noqa: E402
from ariadne.vo.model import AnySensorVO, VOConfig, mirror_batch  # noqa: E402


def test_render_shapes_and_conditions():
    w = make_tunnel(0)
    c = w.centerline
    pose = np.array([*c[2], 0.0])
    cam = Camera()
    lit, dark = render(w, pose, cam, "lit"), render(w, pose, cam, "dark")
    assert lit["rgb"].shape == (3, cam.height, cam.width)
    assert lit["rgb"].mean() > 5 * dark["rgb"].clip(0).mean()  # dark kills the camera
    assert np.allclose(lit["thermal"].mean(), dark["thermal"].mean(), atol=0.05)  # thermal does not care


@pytest.mark.parametrize("mods", [("rgb",), ("depth", "thermal"), ("rgb", "depth", "thermal")])
def test_model_runs_on_any_subset(mods):
    arr = synth_pairs([0], 8, np.random.default_rng(0))
    b, y = to_torch_batch(arr, np.arange(8), mods)
    m = AnySensorVO(VOConfig()).eval()
    mean, logvar = m(b)
    assert mean.shape == (8, 3) and logvar.shape == (8, 3)


def test_mirror_batch_flips_images_and_yaw():
    arr = synth_pairs([0], 4, np.random.default_rng(1))
    b, _ = to_torch_batch(arr, np.arange(4))
    mb = mirror_batch(b)
    assert torch.allclose(mb["rgb_prev"], torch.flip(b["rgb_prev"], dims=[3]))
    assert torch.allclose(mb["prior"][:, 0], -b["prior"][:, 0])


def test_tiny_overfit_loss_drops():
    torch.manual_seed(0)
    arr = synth_pairs([0], 32, np.random.default_rng(2))
    b, y = to_torch_batch(arr, np.arange(32))
    m = AnySensorVO(VOConfig(modality_dropout=0.0))
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    first = None
    for _ in range(60):
        mean, lv = m(b)
        loss = gaussian_nll(mean, lv, y / 0.1) + 0.5 * mirror_consistency(mean, m(mirror_batch(b))[0])
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first - 0.5


def test_estimator_ignores_prior_by_default(tmp_path):
    """The fused VO must not see the wheel/gyro prior, or the EKF counts the gyro twice."""
    import numpy as np
    import torch

    from ariadne.vo.infer import VOEstimator
    from ariadne.vo.model import AnySensorVO, VOConfig

    m = AnySensorVO(VOConfig())
    torch.save({"state_dict": m.state_dict(), "cfg": m.cfg.__dict__}, tmp_path / "vo.pt")
    cfg = m.cfg
    rng = np.random.default_rng(0)
    f = lambda: {"rgb": rng.random((3, cfg.height, cfg.width)).astype(np.float32)}
    a, b = f(), f()
    est = VOEstimator(str(tmp_path / "vo.pt"), modalities=("rgb",))
    d1, _ = est.step(a, b, np.array([0.3, 0.2, 1.0, 1.0]))
    d2, _ = est.step(a, b, np.array([-0.3, 0.0, 1.0, 1.0]))
    assert np.allclose(d1, d2)
    est.use_prior = True
    d3, _ = est.step(a, b, np.array([-0.3, 0.0, 1.0, 1.0]))
    assert not np.allclose(d1, d3)
