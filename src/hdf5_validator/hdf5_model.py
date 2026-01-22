# -*- coding: utf-8 -*-
"""
HDF5数据模型，用于读取和访问HDF5文件数据
参考hdf5_viewer的实现，但专注于验证用途
"""
import numpy as np
import h5py
import cv2
from typing import List, Dict, Any, Optional


class HDF5Model:
    """HDF5数据模型，用于管理和处理HDF5数据（验证器版本）"""
    
    def __init__(self, file_path: str):
        """
        初始化HDF5模型
        
        Args:
            file_path: HDF5文件路径
        """
        self.file_path = file_path
        self.file = None
        self.frame_count = 0
        self.image_keys = []
        self.data_keys = []
        self.compressed = False
        self.compress_len = None
        
        # 打开文件并初始化
        self._open_file()
        self._initialize()
        
    def _open_file(self):
        """打开HDF5文件（只读模式）"""
        try:
            self.file = h5py.File(self.file_path, 'r')
        except Exception as e:
            raise RuntimeError(f"无法打开HDF5文件: {e}")
    
    def _check_compression(self):
        """检测HDF5文件是否使用了图像压缩"""
        try:
            self.compressed = self.file.attrs.get('compress', False)
            
            if self.compressed:
                if 'compress_len' in self.file:
                    self.compress_len = self.file['compress_len'][()]
                else:
                    self.compressed = False
        except Exception as e:
            self.compressed = False
            self.compress_len = None
    
    def _initialize(self):
        """初始化模型数据"""
        self._check_compression()
        
        # 获取帧数
        self.frame_count = 0
        
        # 首先尝试从observations/images路径获取帧数
        try:
            if 'observations' in self.file and 'images' in self.file['observations']:
                images_group = self.file['observations/images']
                for cam_name in images_group.keys():
                    dataset = images_group[cam_name]
                    if isinstance(dataset, h5py.Dataset) and len(dataset.shape) > 0:
                        self.frame_count = dataset.shape[0]
                        break
        except Exception as e:
            pass
        
        # 如果没有从图像获取到帧数，从其他数据集获取
        if self.frame_count == 0:
            for key in self.file.keys():
                try:
                    dataset = self.file[key]
                    if isinstance(dataset, h5py.Dataset) and len(dataset.shape) > 0:
                        if dataset.shape[0] > 1:
                            self.frame_count = dataset.shape[0]
                            break
                except Exception as e:
                    continue
        
        if self.frame_count == 0:
            self.frame_count = 1
        
        # 获取图像键和数据键
        self._find_keys()
    
    def _find_keys(self):
        """查找图像键和数据键"""
        self.image_keys = []
        self.data_keys = []

        def visit_item(name, obj):
            if isinstance(obj, h5py.Dataset):
                if self._is_image_dataset(obj):
                    self.image_keys.append(name)
                else:
                    self.data_keys.append(name)

        self.file.visititems(visit_item)
    
    def _is_image_dataset(self, dataset):
        """判断数据集是否为图像"""
        dataset_name = dataset.name
        if '/images/' in dataset_name:
            if dataset.dtype == np.uint8:
                if len(dataset.shape) == 2:
                    return True
                elif len(dataset.shape) >= 3 and (dataset.shape[-1] == 3 or dataset.shape[-1] == 4):
                    return True
        
        return (len(dataset.shape) >= 3 and 
                (dataset.shape[-1] == 3 or dataset.shape[-1] == 4) and
                dataset.dtype in [np.uint8, np.int8])
    
    def close(self):
        """关闭HDF5文件"""
        if self.file:
            self.file.close()
            self.file = None
    
    def __del__(self):
        """析构函数，确保文件被关闭"""
        self.close()
    
    def is_compressed(self) -> bool:
        """检查数据集是否使用了图像压缩"""
        return self.compressed
    
    def get_frame_count(self) -> int:
        """获取帧数"""
        return self.frame_count
    
    def get_image_keys(self) -> List[str]:
        """获取所有图像键"""
        return self.image_keys
    
    def get_data_keys(self) -> List[str]:
        """获取所有数据键"""
        return self.data_keys
    
    def get_image(self, key: str, frame_idx: int) -> Optional[np.ndarray]:
        """获取指定帧的图像，自动处理压缩和非压缩的情况"""
        if key not in self.image_keys or not (0 <= frame_idx < self.frame_count):
            return None
        
        raw_image_data = self.file[key][frame_idx]
        
        if not self.compressed:
            return raw_image_data
        
        return self._decode_compressed_image(key, frame_idx, raw_image_data)
    
    def _decode_compressed_image(self, key: str, frame_idx: int, compressed_data: np.ndarray) -> Optional[np.ndarray]:
        """解码压缩的图像数据"""
        try:
            if "_depth" in key:
                return compressed_data
            
            image_keys = self.get_image_keys()
            non_depth_keys = [k for k in image_keys if "_depth" not in k]
            non_depth_keys.sort()
            
            if key not in non_depth_keys:
                return compressed_data
            
            cam_id = non_depth_keys.index(key)
            
            if self.compress_len is None:
                return compressed_data
            
            if cam_id >= self.compress_len.shape[0] or frame_idx >= self.compress_len.shape[1]:
                return compressed_data
            
            compressed_length = int(self.compress_len[cam_id, frame_idx])
            max_reasonable_length = len(compressed_data)
            
            if compressed_length <= 0 or compressed_length > max_reasonable_length:
                if len(compressed_data) > 0:
                    compressed_length = len(compressed_data)
                else:
                    return None
            
            valid_compressed_data = compressed_data[:compressed_length]
            decoded_image = cv2.imdecode(valid_compressed_data, cv2.IMREAD_COLOR)
            
            if decoded_image is None:
                return None
            
            return decoded_image
            
        except Exception as e:
            return None
    
    def get_data(self, key: str, frame_idx: Optional[int] = None) -> Any:
        """获取指定帧的数据"""
        if key not in self.file:
            return None
        
        dataset = self.file[key]
        
        try:
            if len(dataset.shape) == 0:
                return dataset[()]
            
            if dataset.size == 0:
                return None
            
            if frame_idx is not None:
                if frame_idx < 0 or frame_idx >= self.frame_count:
                    return None
                
                if frame_idx >= dataset.shape[0]:
                    if dataset.shape[0] > 0:
                        return dataset[dataset.shape[0] - 1]
                    else:
                        return None
                
                return dataset[frame_idx]
            else:
                return dataset[()]
                    
        except Exception as e:
            try:
                return dataset[()]
            except:
                return None
    
    def get_data_info(self, key: str) -> Dict[str, Any]:
        """获取数据集信息"""
        try:
            if key in self.file:
                dataset = self.file[key]
                return {
                    'shape': dataset.shape,
                    'dtype': str(dataset.dtype),
                    'dims': len(dataset.shape),
                    'size': dataset.size
                }
        except Exception as e:
            return {
                'shape': '未知',
                'dtype': '未知',
                'dims': 0,
                'size': 0,
                'error': str(e)
            }
        return {}
    
    def get_joint_state_keys(self) -> List[str]:
        """
        获取关节状态数据键（改进版）
        使用路径前缀 + 关键词的组合判断，提高准确性
        """
        joint_keys = []
        # 关节相关的关键词（更精确）
        joint_keywords = ['joint', 'position', 'velocity', 'torque', 'current', 'cur']
        # 状态相关的路径前缀
        state_paths = ['/state/', '/observations/']
        
        for key in self.data_keys:
            key_lower = key.lower()
            # 检查是否在状态相关路径下，且包含关节相关关键词
            is_in_state_path = any(path in key for path in state_paths)
            has_joint_keyword = any(kw in key_lower for kw in joint_keywords)
            
            # 更精确的判断：在state路径下且包含joint相关关键词
            if is_in_state_path and has_joint_keyword:
                joint_keys.append(key)
            # 或者路径直接包含joint
            elif '/joint' in key_lower:
                joint_keys.append(key)
        
        return joint_keys
    
    def get_sensor_keys(self) -> List[str]:
        """获取传感器数据键"""
        sensor_keys = []
        sensor_keywords = ['sensor', 'force', 'torque', 'tactile', 'touch', 'imu', 'accelerometer', 'gyroscope']
        sensor_paths = ['/observations/sensors/', '/sensors/', '/observations/']
        
        for key in self.data_keys:
            key_lower = key.lower()
            is_in_sensor_path = any(path in key for path in sensor_paths)
            has_sensor_keyword = any(kw in key_lower for kw in sensor_keywords)
            
            if is_in_sensor_path or has_sensor_keyword:
                # 排除已经在关节状态中的字段
                if key not in self.get_joint_state_keys():
                    sensor_keys.append(key)
        
        return sensor_keys
    
    def get_action_keys(self) -> List[str]:
        """获取动作/控制命令数据键"""
        action_keys = []
        action_keywords = ['action', 'command', 'control', 'actuator']
        action_paths = ['/actions/', '/commands/', '/control/']
        
        for key in self.data_keys:
            key_lower = key.lower()
            is_in_action_path = any(path in key for path in action_paths)
            has_action_keyword = any(kw in key_lower for kw in action_keywords)
            
            if is_in_action_path or has_action_keyword:
                action_keys.append(key)
        
        return action_keys
    
    def get_metadata_keys(self) -> List[str]:
        """获取元数据键（配置信息、采集信息等）"""
        metadata_keys = []
        metadata_keywords = ['collection', 'robot', 'config', 'metadata', 'info', 'frequency', 'number']
        
        for key in self.data_keys:
            key_lower = key.lower()
            # 根级字段且包含元数据关键词
            if '/' not in key or key.count('/') == 0:
                if any(kw in key_lower for kw in metadata_keywords):
                    metadata_keys.append(key)
            # 或者在metadata/config路径下
            elif '/metadata/' in key or '/config/' in key:
                metadata_keys.append(key)
        
        return metadata_keys
    
    def get_other_data_keys(self) -> List[str]:
        """获取其他未分类的数据键（排除已分类的）"""
        classified_keys = set()
        classified_keys.update(self.get_joint_state_keys())
        classified_keys.update(self.get_sensor_keys())
        classified_keys.update(self.get_action_keys())
        classified_keys.update(self.get_metadata_keys())
        
        other_keys = [key for key in self.data_keys if key not in classified_keys]
        return other_keys
