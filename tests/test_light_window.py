"""A moving window over a light bake: old light fades by the leak law, and the frames become a clip."""
import numpy as np
import pytest

from camera_designer import light_window as lw
from camera_designer.light_bake import DRAWN_FIELDS
from tests.test_light_bake import _bake


def _bursts(bake):
    for _, count, path in bake.chunks():
        with np.load(path) as chunk:
            yield {key: chunk[key] for key in DRAWN_FIELDS}, int(chunk["roots"]), count


@pytest.mark.parametrize("view", ["top", "eye"])
def test_a_window_is_the_weighted_mean_of_its_bursts_per_root(tmp_path, view):
    bake, history = _bake(tmp_path, chunks=4), 25.
    window = lw.LightWindow(bake, view, history)
    films, ages = [], []
    for number, (rays, roots, bursts) in enumerate(_bursts(bake)):
        window.add(rays, roots, bursts)
        films.append(bake.draw(view, chunks=[bake.chunks()[number]]))
        ages = [age + bursts for age in ages] + [0]
    weight = np.exp(-np.array(ages) / history)
    weight /= weight.sum()                  # chunks of as many bursts each
    film = window.film()
    for key in set().union(*films) - {"roots", "chunks"}:
        wanted = sum(w * f[key] / f["roots"] for w, f in zip(weight, films) if key in f)
        np.testing.assert_allclose(film[key] / film["roots"], wanted, rtol=1e-4, atol=1e-5 * wanted.max())


def test_a_burst_dealt_out_over_frames_brings_the_same_light(tmp_path):
    bake = _bake(tmp_path, chunks=1)
    rays, roots, _ = next(_bursts(bake))
    whole, dealt = lw.LightWindow(bake, "top", 1e6), lw.LightWindow(bake, "top", 1e6)
    whole.add(rays, roots)
    for k in range(4):
        dealt.add({key: value[k::4] for key, value in rays.items()}, roots / 4, 1 / 4)
    a, b = whole.film(), dealt.film()
    assert a["roots"] == pytest.approx(b["roots"], rel=1e-6)
    for key in set(a) - {"roots"}:
        np.testing.assert_allclose(b[key], a[key], rtol=1e-4)


def test_a_moving_camera_slides_over_the_saved_rays(tmp_path):
    from camera_designer.beam_diagram import OverheadPlane
    bake = _bake(tmp_path, chunks=3)
    cameras = [OverheadPlane((0., 1. + .1 * k), (0., 1.), 60) for k in range(4)]
    film = list(lw.moving_frames(bake, "clip", cameras, chunks_per_frame=2, brightness={"lamp:a": 1., "laser-b": 1.},
                                 video_width=30, bloom=0.))
    assert len(film) == 4 and all(frame.shape[1] == 30 and frame.max() > 0 for frame in film)
    with pytest.raises(ValueError, match="fewer than"):
        next(lw.moving_frames(bake, "clip", cameras, chunks_per_frame=9, brightness={}, video_width=30))


@pytest.mark.parametrize("kind", lw.CLIP_KINDS)
def test_a_clip_holds_every_frame(tmp_path, kind):
    from PIL import Image
    frames = [np.full((16, 24, 3), 40 * k, np.uint8) for k in range(1, 5)]
    path = lw.write_clip(tmp_path / f"clip.{kind}", iter(frames), fps=8, kind=kind)
    if kind == "avi":
        data = path.read_bytes()
        assert data[:4] == b"RIFF" and data.count(b"\xff\xd8\xff") == 4
    else:
        assert Image.open(path).n_frames == 4


def test_new_bursts_are_traced_until_the_rays_are_in(tmp_path, monkeypatch):
    from camera_designer import studio_beam_preview_worker as worker
    bake = _bake(tmp_path, chunks=1)

    class Bursts:
        def __init__(self, *_, **__):
            pass

        def burst(self, seed, budget, sink):
            return 30

        def close(self):
            pass

    monkeypatch.setattr(worker, "BeamBursts", Bursts)
    empty = {key: np.zeros((0, 3) if key.endswith("_m") and key != "path_m" else 0, np.float32)
             for key in ("start_m", "end_m", "power", "lane", "source", "bounce", "hit_triangle", "phase_rad", "path_m")}
    monkeypatch.setattr(bake, "burst", lambda bursts, seed, budget: (30, empty))
    assert bake.trace(rays=100, chunk_bursts=2) == 120
    assert bake.rays_traced() == 220
