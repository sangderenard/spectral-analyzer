"""Live CPU/GPU VCM gate on the same bounded glass receiver fixture.

The partly crossing pane gives light paths a specular predecessor while the
camera still sees the diffuse receiver as its first surface.  This catches a
missing first-surface weld and a missing material evaluator binding.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t5_cpu_gpu_parity import run  # noqa: E402


def test_vcm_merges_at_first_camera_surface_on_cpu_and_gpu(capfd):
    options = dict(use_glass=True, vcm_enabled=True, vcm_radius_m=.2,
                   camera_bounces=4, light_roots=8192)
    gpu = run(False, **options)
    gpu_log = capfd.readouterr().err
    gpu_receipt = re.search(
        r"\[VCM-debug\].*?spectral-merges=(\d+).*?"
        r"first-surface-response=(\d+) energy-rgb=([0-9.eE+-]+)",
        gpu_log,
    )
    assert gpu_receipt is not None, gpu_log[-2000:]

    cpu = run(True, **options)
    cpu_log = capfd.readouterr().err
    cpu_receipt = re.search(
        r"\[VCM-cpu\].*?positive-bands=(\d+) "
        r"first-surface-positive=(\d+).*?energy_rgb=([0-9.eE+-]+)",
        cpu_log,
    )
    assert cpu_receipt is not None, cpu_log[-2000:]

    gpu_merges, gpu_first, gpu_energy = (
        int(gpu_receipt[1]), int(gpu_receipt[2]), float(gpu_receipt[3]))
    cpu_merges, cpu_first, cpu_energy = (
        int(cpu_receipt[1]), int(cpu_receipt[2]), float(cpu_receipt[3]))
    assert gpu_merges > 0 and cpu_merges > 0
    assert gpu_first > 0 and cpu_first > 0
    assert np.isfinite(gpu.image).all() and np.isfinite(cpu.image).all()
    assert gpu_energy > 0 and cpu_energy > 0
    # This bounded receiver's integrated weld is below 0.05 with the path
    # throughput contract.  Dividing by the whole path-density sum again
    # produced about 0.20 and over-weighted sampled predecessor edges.
    assert gpu_energy < .05 and cpu_energy < .05
    # The GPU and CPU launches use separate sampled populations.  Compare
    # integrated merge energy, not their sparse individual pixel locations.
    assert abs(gpu_energy - cpu_energy) / max(gpu_energy, cpu_energy) < .2
