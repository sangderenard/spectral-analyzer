"""A moving window over a light bake: a view's film that forgets old bursts as new ones come in.

    LightWindow   the film of one view under the leak law (beam_diagram_equations): every burst fades what is there and
                  adds its own light, so the picture stands for about the last `history` bursts. Its film is drawn by
                  the same pictures as a bake's own.
    LiveLight     a LightWindow fed by the bake's job on open tracers. It starts filled from the bake's saved rays.
    animation     frames of a LiveLight, or of a camera that moves while the window slides over the saved rays.
    write_clip    frames as an MJPEG AVI, an animated PNG or a GIF.

New bursts here are shown and forgotten: they are never added to the bake.
"""
from __future__ import annotations

import numpy as np

from camera_designer.light_bake import DRAWN_FIELDS

CLIP_KINDS = ("avi", "apng", "gif")


def _leak(gain, bursts, roots, history):
    """(gain, share) after `bursts` bursts, `roots` roots in all."""
    from camera_designer.beam_diagram import LAWS
    step = LAWS("leak", 1, gain=np.array([gain]), roots=np.array([float(roots)]), dt=np.array([float(bursts)]),
                tau=np.array([float(history)]))
    return tuple(float(np.asarray(step[name]).reshape(-1)[0]) for name in ("gain_next", "share"))


class LightWindow:
    def __init__(self, bake, view, history):
        if not history >= 1:
            raise ValueError("A window remembers at least one burst")
        self.bake, self.view, self.history = bake, view, float(history)
        camera = bake.view(view)
        self.shape = camera.height, camera.width
        self.store, self.gain, self.empty, self.bursts = {}, 1., 1., 0

    def add(self, rays, roots, bursts=1):
        """`bursts` bursts of `roots` roots in all, with their rays as a chunk keeps them (None for none seen)."""
        if not roots > 0:
            raise ValueError("Light needs the roots it came from")
        if self.gain < 1e-6:                    # folded in before the light sums leave float32's range
            for value in self.store.values():
                value *= self.gain
            self.gain = 1.
        before = self.gain
        self.gain, share = _leak(before, bursts, roots, self.history)
        self.empty *= self.gain / before
        for key, pixel, weight in () if rays is None else self.bake.deposits(self.view, rays):
            if key not in self.store:
                self.store[key] = np.zeros(self.shape[0] * self.shape[1], np.float32)
            np.add.at(self.store[key], pixel, (weight * share).astype(np.float32))
        self.bursts += bursts

    def film(self):
        """The window as a bake's film. Its light is already per root; `roots` is how full the window is."""
        if not self.bursts:
            raise ValueError("The window has no light yet")
        return {**{key: (value * np.float32(self.gain)).reshape(self.shape) for key, value in self.store.items()},
                "roots": 1. - self.empty}


class LiveLight:
    """Close it to stop its tracers."""

    def __init__(self, bake, view, *, history, ray_budget, seed=None, gpu=True, report=None, map_rays=None):
        from camera_designer.studio_beam_preview_worker import BeamBursts
        bake.verify()
        self.bake, self.ray_budget = bake, int(ray_budget)
        self.window = LightWindow(bake, view, history)
        # A terminal optical element must act on both saved and live flights.
        self.map_rays = map_rays
        self.seed = bake.next_seed() if seed is None else int(seed)
        self.bursts = BeamBursts(bake.folder / "job/subject.npz", bake.folder / "job/config.json", gpu=gpu)
        # the newest saved chunks that together hold one history of bursts, oldest first
        fill, held = [], 0
        for chunk in reversed(bake.chunks()):
            if held >= history:
                break
            fill, held = [chunk, *fill], held + chunk[1]
        for done, (_, bursts, path) in enumerate(fill):
            if report:
                report(done, len(fill))
            with np.load(path) as saved:
                rays = {key: saved[key] for key in DRAWN_FIELDS}
                self.window.add(map_rays(rays) if map_rays else rays, int(saved["roots"]), bursts)

    def trace(self):
        """The next burst: (roots, rays)."""
        burst = self.bake.burst(self.bursts, self.seed, self.ray_budget)
        self.seed += 1
        return (burst[0], self.map_rays(burst[1])) if self.map_rays else burst

    def step(self, count=1):
        for _ in range(count):
            roots, rays = self.trace()
            self.window.add(rays, roots)

    def stream(self, fps):
        """The window for ever, `fps` times a second or as fast as the reader takes it. Bursts are traced on a thread
        of their own; each is dealt out over as many frames as pass while the next one is traced, every frame taking
        an equal share of its ray segments and of its roots."""
        import time
        from queue import Empty, Queue
        from threading import Event, Thread

        ready, stop, failed = Queue(2), Event(), []

        def work():
            try:
                while not stop.is_set():
                    began = time.monotonic()
                    roots, rays = self.trace()
                    ready.put((roots, rays, time.monotonic() - began))
            except Exception as error:      # told by the reader's thread
                failed.append(error)

        tracer = Thread(target=work, daemon=True)
        tracer.start()
        due, frame_s = time.monotonic(), 1. / fps
        try:
            while True:
                try:
                    roots, rays, traced_s = ready.get(timeout=.5)
                except Empty:
                    if failed:
                        raise failed[0]
                    continue
                shares = max(1, round(traced_s / frame_s))
                for k in range(shares):
                    began = time.monotonic()
                    self.window.add(None if rays is None else {key: value[k::shares] for key, value in rays.items()},
                                    roots / shares, 1. / shares)
                    yield self.window
                    due = max(due + 1. / fps, time.monotonic())
                    time.sleep(max(0., due - time.monotonic()))
                    frame_s = time.monotonic() - began
        finally:
            stop.set()
            while tracer.is_alive():        # it may be waiting to hand over a burst
                try:
                    ready.get(timeout=.05)
                except Empty:
                    pass
            tracer.join()

    def close(self):
        self.bursts.close()





def scaled(image, width):
    """An 8 bit picture at another width, its own shape kept."""
    from PIL import Image
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    if width == image.shape[1]:
        return image
    return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS))


def live_frames(bake, view, *, frames, bursts_per_frame, history, ray_budget, brightness, video_width, gpu=True,
                report=None, **look):
    """A still camera: 8 bit frames, each `bursts_per_frame` bursts after the last. The exposure is the first's."""
    from camera_designer.light_bake_picture import drawn, exposures
    live, gains = LiveLight(bake, view, history=history, ray_budget=ray_budget, gpu=gpu), None
    try:
        for number in range(frames):
            if report:
                report(number, frames)
            live.step(bursts_per_frame)
            film = live.window.film()
            gains = gains or exposures(bake, film, brightness)
            yield scaled(drawn(bake, view, film, gains, **look), video_width)
    finally:
        live.close()


def moving_frames(bake, view, cameras, *, chunks_per_frame, brightness, video_width, report=None, **look):
    """A moving camera: each of `cameras` sees a window of `chunks_per_frame` saved chunks, one chunk on from the
    last camera's, and round again at the end. `view` is the name of a working view."""
    from camera_designer.light_bake_picture import drawn, exposures
    chunks, gains = bake.chunks(), None
    if len(chunks) < chunks_per_frame:
        raise ValueError(f"The bake has {len(chunks)} chunks of rays, fewer than a frame's {chunks_per_frame}")
    for number, camera in enumerate(cameras):
        if report:
            report(number, len(cameras))
        bake.add_view(view, camera)
        film = bake.draw(view, chunks=[chunks[(number + k) % len(chunks)] for k in range(chunks_per_frame)])
        gains = gains or exposures(bake, film, brightness)
        yield scaled(drawn(bake, view, film, gains, **look), video_width)


def jpeg(image, quality=92):
    from io import BytesIO
    from PIL import Image
    out = BytesIO()
    Image.fromarray(image).save(out, "JPEG", quality=quality, subsampling=0)
    return out.getvalue()


def write_clip(path, frames, *, fps, kind):
    """Write 8 bit frames as they come."""
    from PIL import Image
    if kind not in CLIP_KINDS:
        raise ValueError(f"A clip is one of {', '.join(CLIP_KINDS)}")
    if kind == "avi":
        from src.common.tensors.compression.containers.avi import MJPEGAVIWriter
        writer = None
        try:
            for frame in frames:
                if writer is None:
                    writer = MJPEGAVIWriter(path, width=frame.shape[1], height=frame.shape[0], fps=fps).__enter__()
                writer.append_frame(jpeg(frame))
        finally:
            if writer is not None:
                writer.__exit__(None, None, None)
        return path
    pictures = [Image.fromarray(frame) for frame in frames]
    pictures[0].save(path, format={"apng": "PNG", "gif": "GIF"}[kind], save_all=True, append_images=pictures[1:],
                     duration=round(1000 / fps), loop=0)
    return path
