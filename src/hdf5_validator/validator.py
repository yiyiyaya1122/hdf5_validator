import yaml
import h5py


class ValidationError(Exception):
    pass


def load_schema(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _check_dtype(dset, expected):
    if expected is None:
        return True, None
    actual = str(dset.dtype)
    return (actual == expected, f"dtype mismatch: expected {expected}, got {actual}")


def _check_shape(dset, expected_shape):
    if expected_shape is None:
        return True, None
    actual = tuple(dset.shape)
    if len(expected_shape) != len(actual):
        return False, f"shape rank mismatch: expected {expected_shape}, got {actual}"
    for i, (exp_dim, act_dim) in enumerate(zip(expected_shape, actual)):
        if exp_dim is None:
            continue
        if exp_dim != act_dim:
            return False, f"shape mismatch at dim {i}: expected {exp_dim}, got {act_dim}"
    return True, None


def _check_attrs(h5obj, expected_attrs):
    errors = []
    for key, spec in (expected_attrs or {}).items():
        req = True
        expected_value = None
        if isinstance(spec, dict):
            req = spec.get("required", True)
            expected_value = spec.get("value", None)
        if key not in h5obj.attrs:
            if req:
                errors.append(f"missing attribute '{key}'")
            continue
        if expected_value is not None:
            actual = h5obj.attrs[key]
            if isinstance(actual, (bytes, bytearray)):
                actual = actual.decode(errors='ignore')
            if actual != expected_value:
                errors.append(f"attribute '{key}' value mismatch: expected {expected_value}, got {actual}")
    return errors


def validate_hdf5(h5_path, schema_or_path):
    """Validate HDF5 file against schema. Schema can be dict or path to YAML.

    Schema format (minimal example):
    ---
    groups:
      mygroup:
        datasets:
          mydset:
            dtype: float32
            shape: [None, 3]
            attrs:
              unit: { value: "m", required: true }
        attrs:
          version: { value: "1.0" }
    datasets:
      root_dataset:
        dtype: int32
        shape: [100]

    Returns (is_valid: bool, errors: list[str])
    """
    if isinstance(schema_or_path, str):
        schema = load_schema(schema_or_path)
    else:
        schema = schema_or_path

    errors = []
    with h5py.File(h5_path, "r") as f:
        # Check root-level datasets
        datasets_spec = (schema or {}).get("datasets", {})
        for dname, dspec in datasets_spec.items():
            if dname not in f:
                errors.append(f"missing dataset '{dname}' at root")
                continue
            dset = f[dname]
            ok, msg = _check_dtype(dset, dspec.get("dtype"))
            if not ok:
                errors.append(f"{dname}: {msg}")
            ok, msg = _check_shape(dset, dspec.get("shape"))
            if not ok:
                errors.append(f"{dname}: {msg}")
            errors.extend([f"{dname}: {e}" for e in _check_attrs(dset, dspec.get("attrs"))])

        # Check groups recursively (only one level nested support via recursion)
        def check_group(h5group, gspec, path):
            # attrs of group
            errors.extend([f"{path}: {e}" for e in _check_attrs(h5group, gspec.get("attrs"))])
            # datasets in group
            for dname, dspec in gspec.get("datasets", {}).items():
                if dname not in h5group:
                    errors.append(f"missing dataset '{dname}' in {path}")
                    continue
                dset = h5group[dname]
                ok, msg = _check_dtype(dset, dspec.get("dtype"))
                if not ok:
                    errors.append(f"{path}/{dname}: {msg}")
                ok, msg = _check_shape(dset, dspec.get("shape"))
                if not ok:
                    errors.append(f"{path}/{dname}: {msg}")
                errors.extend([f"{path}/{dname}: {e}" for e in _check_attrs(dset, dspec.get("attrs"))])
            # subgroups
            for gname, gspec_child in gspec.get("groups", {}).items():
                if gname not in h5group:
                    errors.append(f"missing group '{gname}' in {path}")
                    continue
                sub = h5group[gname]
                check_group(sub, gspec_child, f"{path}/{gname}".rstrip('/'))

        for gname, gspec in (schema or {}).get("groups", {}).items():
            if gname not in f:
                errors.append(f"missing group '{gname}' at root")
                continue
            group = f[gname]
            check_group(group, gspec, f"/{gname}")

    return (len(errors) == 0), errors
