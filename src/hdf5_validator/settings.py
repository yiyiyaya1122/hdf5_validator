"""Simple settings persistence for hdf5_validator GUI.
Stores a JSON config in the user's home directory: ~/.hdf5_validator.json
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any

DEFAULTS = {
    "compress_camera_names": ["cam_high", "cam_left_wrist", "cam_right_wrist"],
    "batch_workers": 4,
    "retry_threshold": 3,
    "jpeg_quality": 70
}


def _get_config_path() -> Path:
    return Path.home() / '.hdf5_validator.json'


def load_settings() -> Dict[str, Any]:
    p = _get_config_path()
    if p.exists():
        try:
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    return DEFAULTS.copy()
                out = DEFAULTS.copy()
                out.update(data)
                return out
        except Exception:
            return DEFAULTS.copy()
    return DEFAULTS.copy()


def save_settings(cfg: Dict[str, Any]) -> None:
    p = _get_config_path()
    try:
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        # failing to persist should not break the app
        pass
