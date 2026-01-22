import os
import sys
import tempfile
import yaml
import h5py
import numpy as np

# Ensure 'src' is importable when running tests from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from hdf5_validator.validator import validate_hdf5


def _make_sample_h5(path):
    with h5py.File(path, "w") as f:
        f.create_dataset("root_data", data=np.zeros((10, 3), dtype=np.float32))
        mg = f.create_group("measurements")
        d = mg.create_dataset("sensor", data=np.zeros((5, 3), dtype=np.float32))
        mg.attrs["version"] = "1.0"
        d.attrs["unit"] = "m"


def test_validate_success(tmp_path):
    h5path = tmp_path / "sample.h5"
    _make_sample_h5(str(h5path))

    schema = {
        "datasets": {
            "root_data": {"dtype": "float32", "shape": [10, 3]}
        },
        "groups": {
            "measurements": {
                "attrs": {"version": {"value": "1.0"}},
                "datasets": {"sensor": {"dtype": "float32", "shape": [None, 3], "attrs": {"unit": {"value": "m"}}}}
            }
        }
    }

    valid, errors = validate_hdf5(str(h5path), schema)
    assert valid
    assert errors == []


def test_validate_failure(tmp_path):
    h5path = tmp_path / "sample.h5"
    _make_sample_h5(str(h5path))

    # wrong dtype requirement
    schema = {
        "datasets": {"root_data": {"dtype": "int32", "shape": [10, 3]}}
    }
    valid, errors = validate_hdf5(str(h5path), schema)
    assert not valid
    assert any("dtype mismatch" in e for e in errors)
