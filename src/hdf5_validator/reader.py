import h5py


def _node_info(node):
    """Return a dict describing a group or dataset node."""
    info = {
        "type": "group" if isinstance(node, h5py.Group) else "dataset",
        "attrs": {k: node.attrs[k].tolist() if hasattr(node.attrs[k], 'tolist') else node.attrs[k] for k in node.attrs},
    }
    if isinstance(node, h5py.Dataset):
        info.update({
            "shape": tuple(node.shape),
            "dtype": str(node.dtype),
        })
    return info


def _build_tree(node):
    tree = _node_info(node)
    if isinstance(node, h5py.Group):
        tree["children"] = {}
        for name, child in node.items():
            tree["children"][name] = _build_tree(child)
    return tree


def get_structure(path):
    """Open HDF5 file and return nested dictionary describing the structure.

    Returns the structure of the root group.
    """
    with h5py.File(path, "r") as f:
        return _build_tree(f)
