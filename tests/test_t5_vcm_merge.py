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
                   camera_bounces=4, light_roots=32768)
    gpu_pattern = (
        r"\[VCM-debug\].*?spectral-merges=(\d+).*?"
        r"first-surface-response=(\d+) energy-rgb=([0-9.eE+-]+)"
    )
    cpu_pattern = (
        r"\[VCM-cpu\].*?positive-bands=(\d+) "
        r"first-surface-positive=(\d+).*?energy_rgb=([0-9.eE+-]+)"
    )
    gpu_energies, cpu_energies = [], []
    for _ in range(3):
        for force_cpu, pattern, energies in (
            (False, gpu_pattern, gpu_energies),
            (True, cpu_pattern, cpu_energies),
        ):
            result = run(force_cpu, **options)
            log = capfd.readouterr().err
            receipt = re.search(pattern, log)
            assert receipt is not None, log[-2000:]
            merges, first, energy = (
                int(receipt[1]), int(receipt[2]), float(receipt[3]))
            assert merges > 0 and first > 0
            assert np.isfinite(result.image).all()
            energies.append(energy)
    # The light paths cross a delta glass pane before the receiver.  VC cuts
    # at that pane have zero connectable density, leaving the diffuse weld
    # with substantial weight.  The former GPU flag bit and permissive CPU
    # cut test suppressed this fixture's merge below 0.05.
    assert min(gpu_energies) > .1 and min(cpu_energies) > .1
    # CPU and GPU launch separate sampled populations.  Compare the pooled
    # integrated weld, since a single sparse population can miss a caustic.
    gpu_mean, cpu_mean = np.mean(gpu_energies), np.mean(cpu_energies)
    assert abs(gpu_mean - cpu_mean) / max(gpu_mean, cpu_mean) < .2
