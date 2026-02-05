"""Utility functions adapted from the `data_deal-dev-check-compress` project.
This module provides lightweight wrappers for:
 - finding hdf5 files under a directory
 - basic checks for image decoding and camera names
 - basic compression helper (JPEG-in-HDF5 writing)
 - filtering datasets by frame length and simple stats
 - lightweight annotation embedding wrappers (lazy imports)

Note: heavy dependencies (torch/transformers) are imported lazily only when needed.
"""
from __future__ import annotations

import os
import fnmatch
import h5py
import numpy as np
from typing import List, Tuple, Dict, Any


def find_all_hdf5(dataset_dir: str, skip_mirrored_data: bool = True, rank0_print=print) -> List[str]:
    hdf5_files = []
    for root, dirs, files in os.walk(dataset_dir):
        if 'pointcloud' in root:
            continue
        for filename in fnmatch.filter(files, '*.hdf5'):
            if 'features' in filename:
                continue
            if skip_mirrored_data and 'mirror' in filename:
                continue
            hdf5_files.append(os.path.join(root, filename))
    if len(hdf5_files) == 0:
        rank0_print(f"Found 0 hdf5 datasets found in {dataset_dir}")
    else:
        rank0_print(f'Found {len(hdf5_files)} hdf5 files')
    return hdf5_files


# -- check image functions -------------------------------------------------

def check_cam_name(dataset_path: str, camera_names: List[str] = None) -> bool:
    camera_names = camera_names or ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
    try:
        with h5py.File(dataset_path, 'r', libver='latest', swmr=True) as root:
            for cam_name in camera_names:
                if not root.get(f'/observations/images/{cam_name}', None):
                    return False
        return True
    except Exception:
        return False


def check_image_decoding(dataset_path: str, camera_names: List[str] = None) -> bool:
    """Try decoding compressed images (cv2.imdecode). Returns False on failure.

    This function keeps imports local to avoid requiring opencv when not needed.
    """
    camera_names = camera_names or ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
    try:
        import cv2
    except Exception:
        raise RuntimeError("OpenCV is required for image decoding (install opencv-python or opencv-python-headless)")

    try:
        with h5py.File(dataset_path, 'r', libver='latest', swmr=True) as root:
            for cam_name in camera_names:
                if not root.get(f'/observations/images/{cam_name}', None):
                    return False
                for start_ts, item in enumerate(root[f'/observations/images/{cam_name}']):
                    image = root[f'/observations/images/{cam_name}'][start_ts]
                    image = cv2.imdecode(image, 1)
                    if image is None:
                        return False
        return True
    except Exception:
        return False


# -- simple compression helper (lightweight) -------------------------------

from typing import Callable, Optional

def compress_dataset(input_dataset_path: str, output_dataset_path: str, jpeg_quality: int = 70, progress_callback: Optional[Callable[[float, str], None]] = None) -> None:
    """Compress all non-depth images inside HDF5 using JPEG and write to output.

    progress_callback: optional callable(progress: float [0..1], message: str) used to report progress.
    """
    try:
        import cv2
    except Exception:
        raise RuntimeError("OpenCV is required for image encoding (install opencv-python or opencv-python-headless)")

    if progress_callback:
        progress_callback(0.0, 'start')

    os.makedirs(os.path.dirname(output_dataset_path), exist_ok=True)

    with h5py.File(input_dataset_path, 'r') as infile:
        with h5py.File(output_dataset_path, 'w') as outfile:
            # copy root attrs
            outfile.attrs.update({k: infile.attrs[k] for k in infile.attrs})
            outfile.attrs['compress'] = True

            if progress_callback:
                progress_callback(0.05, 'copying metadata')

            # copy non-image groups/datasets except pointclouds (optional behavior)
            for key in infile.keys():
                if 'pointcloud' in key:
                    # skip pcd special handling for simplicity
                    continue
                if key != 'observations':
                    infile.copy(key, outfile)

            obs_group = infile['observations']
            out_obs_group = outfile.create_group('observations')

            # copy non-image observation data
            for key in obs_group.keys():
                if key not in ('images', 'depth'):
                    out_obs_group.copy(obs_group[key], key)

            image_group = obs_group['images']
            out_image_group = out_obs_group.create_group('images')

            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
            compressed_lens = []

            # compute total number of compress steps for progress reporting
            total_frames = 0
            cam_list = [cn for cn in image_group.keys() if '_depth' not in cn]
            for cam_name in cam_list:
                total_frames += len(image_group[cam_name])

            frames_done = 0
            for cam_index, cam_name in enumerate(image_group.keys()):
                if '_depth' in cam_name:
                    out_image_group.copy(image_group[cam_name], cam_name)
                    continue
                images = image_group[cam_name]
                compressed_images = []
                cam_compressed_lens = []
                for i, image in enumerate(images):
                    res, encoded = cv2.imencode('.jpg', image, encode_param)
                    if not res:
                        raise RuntimeError('cv2.imencode failed')
                    compressed_images.append(encoded)
                    cam_compressed_lens.append(len(encoded))

                    frames_done += 1
                    if progress_callback and total_frames > 0:
                        progress_callback(0.05 + 0.9 * (frames_done / total_frames), f'compressing {cam_name} ({i+1}/{len(images)})')

                # find max length and write padded dataset
                max_len = max(len(x) for x in compressed_images) if compressed_images else 0
                dset = out_image_group.create_dataset(cam_name, (len(compressed_images), max_len), dtype='uint8')
                for i, enc in enumerate(compressed_images):
                    dset[i, :len(enc)] = enc

                compressed_lens.append(cam_compressed_lens)

            if len(compressed_lens) > 0:
                compressed_lens = np.array(compressed_lens)
                outfile.create_dataset('compress_len', data=compressed_lens)

    if progress_callback:
        progress_callback(1.0, 'done')


# -- frame-length filtering helpers ---------------------------------------

def hdf5_to_dict(dataset_list: List[str]) -> List[Dict[str, Any]]:
    to_be_filtered = []
    for dataset in dataset_list:
        files = os.listdir(dataset)
        files = [f for f in files if f.endswith('.hdf5')]
        for file in files:
            file_dict = {}
            file_path = os.path.join(dataset, file)
            file_dict['file_path'] = file_path
            with h5py.File(file_path, 'r') as root:
                try:
                    a = next(iter(root['state/joint_position'].keys()))
                    file_dict['frame_length'] = len(root[f'state/joint_position/{a}'])
                except Exception:
                    try:
                        file_dict['frame_length'] = len(root['observations/qpos'])
                    except Exception:
                        continue
            to_be_filtered.append(file_dict)
    return to_be_filtered


def filter_data_by_std(data: List[Dict[str, Any]], threshold: float = 2.0) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    frame_lengths = np.array([item['frame_length'] for item in data])
    mean = np.mean(frame_lengths)
    std = np.std(frame_lengths)

    if std == 0:
        z_scores = np.zeros_like(frame_lengths)
    else:
        z_scores = np.abs((frame_lengths - mean) / std)

    is_outlier = z_scores >= threshold
    filtered_data = [data[i] for i, valid in enumerate(is_outlier) if valid]
    normal_data = [data[i] for i, valid in enumerate(~is_outlier) if ~valid]

    filtered_lengths = np.array([item['frame_length'] for item in filtered_data]) if filtered_data else np.array([])
    stats = {
        'mean': mean,
        'std': std,
        'min': np.min(frame_lengths) if len(frame_lengths) else 0,
        'max': np.max(frame_lengths) if len(frame_lengths) else 0,
        'filtered_min': np.min(filtered_lengths) if len(filtered_lengths) else 0,
        'filtered_max': np.max(filtered_lengths) if len(filtered_lengths) else 0,
        'filtered_count': len(filtered_data),
        'normal_count': len(normal_data)
    }
    return filtered_data, stats


# -- annotation embedding (lazy) ------------------------------------------

def convert_annotation(input_path: str, output_path: str, model_name_or_path: str = None) -> None:
    """Convert JSON annotations into per-frame embeddings using a Transformer model.

    This function imports heavy libs lazily and raises a helpful error if they're missing.
    """
    try:
        from transformers import AutoTokenizer, AutoModel
        import torch
    except Exception as e:
        raise RuntimeError("Annotation embedding requires 'transformers' and 'torch'. Install them to use this feature.")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path) if model_name_or_path else AutoTokenizer.from_pretrained('distilbert-base-uncased')
    model = AutoModel.from_pretrained(model_name_or_path or 'distilbert-base-uncased')
    model.eval()

    import json
    import pickle

    with open(input_path, 'r') as f:
        data = json.load(f)

    out = {}
    for h5_file, info in data.items():
        instruction = info.get('title', '')
        inputs = tokenizer(instruction, return_tensors='pt')
        with torch.no_grad():
            outputs = model(**inputs)
        instr_emb = outputs.last_hidden_state.sum(1).squeeze().cpu().numpy()
        sub_reason_dict = {}
        sub_reason_embed_dict = {}
        for sub in info.get('actions', []):
            start_frame = sub.get('start_frame', 0)
            end_frame = sub.get('end_frame', 0)
            desc = sub.get('description', '')
            inputs = tokenizer(desc, return_tensors='pt')
            with torch.no_grad():
                outputs = model(**inputs)
            emb = outputs.last_hidden_state.sum(1).squeeze().cpu().numpy()
            for i in range(start_frame, end_frame):
                sub_reason_dict[i] = desc
                sub_reason_embed_dict[i] = emb
        out[h5_file] = {
            'instruction': instruction,
            'instruction_embed': instr_emb,
            'sub_reason': sub_reason_dict,
            'sub_reason_embed': sub_reason_embed_dict,
        }

    with open(output_path, 'wb') as f:
        pickle.dump(out, f)


# -- helper to print hdf5 structure via reader.get_structure ----------------
def print_hdf5_structure(path: str) -> None:
    try:
        from .reader import get_structure
    except Exception:
        print('reader module is unavailable')
        return
    struct = get_structure(path)
    import json
    print(json.dumps(struct, indent=2, ensure_ascii=False))
