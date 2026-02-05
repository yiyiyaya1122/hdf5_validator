import os
import sys
import tempfile
import numpy as np
import h5py

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from hdf5_validator.data_tools import compress_dataset


def _make_image_h5(path, n=5, h=32, w=48):
    with h5py.File(path, 'w') as f:
        obs = f.create_group('observations')
        imgs = obs.create_group('images')
        # cam0
        data = (np.random.randint(0, 255, size=(n, h, w, 3), dtype=np.uint8))
        imgs.create_dataset('cam0', data=data)


def test_compress_dataset_progress(tmp_path):
    try:
        import cv2
    except Exception:
        # OpenCV not available in this environment; skip
        return

    inp = tmp_path / 'in.hdf5'
    out = tmp_path / 'out.hdf5'
    _make_image_h5(str(inp), n=8)

    calls = []

    def cb(frac, msg):
        calls.append((frac, msg))

    compress_dataset(str(inp), str(out), jpeg_quality=50, progress_callback=cb)

    assert os.path.exists(str(out))
    # ensure final callback present and some intermediate progress reported > 0
    assert any(frac > 0 for frac, _ in calls), f'No intermediate progress calls: {calls}'
    assert calls[-1][0] == 1.0
