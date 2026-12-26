"""The photo worker can import the same machine catalogue as Studio export."""
import os
from pathlib import Path
import subprocess
import sys


def test_worker_resolves_engine_toy_package_and_legacy_modules():
    root = Path(os.environ.get('ENGINE_TOY_ROOT',
                               Path(__file__).resolve().parents[2] / 'engine_toy'))
    if not (root / 'studio_parts.py').is_file():
        import pytest
        pytest.skip('Studio machine catalogue unavailable')
    script = ("from camera_designer.marble_preview_worker import _add_engine_toy_path; "
              "_add_engine_toy_path(); "
              "from engine_toy.studio_parts import studio_part_catalog; "
              "assert len(studio_part_catalog()['parts']) > 0")
    env = dict(os.environ, ENGINE_TOY_ROOT=str(root))
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
