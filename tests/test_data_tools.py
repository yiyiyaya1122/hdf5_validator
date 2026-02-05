import os
import h5py
import numpy as np
from pathlib import Path
from hdf5_validator.data_tools import find_all_hdf5, hdf5_to_dict, filter_data_by_std


def _make_sample_h5(path, frame_len=10):
    with h5py.File(path, 'w') as f:
        f.create_dataset('observations/qpos', data=np.zeros((frame_len, 3), dtype=np.float32))


def test_find_and_filter(tmp_path):
    d = tmp_path / "dataset"
    d.mkdir()
    # create 3 hdf5 files with different frame lengths
    for i, fl in enumerate([10, 20, 100]):
        p = d / f"file_{i}.hdf5"
        _make_sample_h5(str(p), frame_len=fl)

    found = find_all_hdf5(str(tmp_path))
    assert len(found) >= 3

    # hdf5_to_dict expects a list of folders containing hdf5 files
    file_dicts = hdf5_to_dict([str(d)])
    assert len(file_dicts) == 3

    filtered, stats = filter_data_by_std(file_dicts, threshold=2)
    # file with length 100 should likely be an outlier
    assert stats['mean'] > 0
