# -*- coding: utf-8 -*-
"""
HDF5验证器主窗口
参考hdf5_viewer的实现，但专注于验证功能
"""
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFileDialog, QMessageBox, QListWidget, QListWidgetItem,
    QScrollArea, QGridLayout, QTextEdit, QSplitter, QGroupBox,
    QProgressDialog, QProgressBar, QSlider, QApplication
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
import os
import numpy as np
import threading

from ..hdf5_model import HDF5Model
from ..validator import validate_hdf5, load_schema
from ..data_tools import compress_dataset, find_all_hdf5, check_cam_name, check_image_decoding
from .image_window import ImageWindow
import concurrent.futures
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLineEdit, QSpinBox


class MainWindow(QMainWindow):
    """HDF5验证器主窗口"""
    
    def __init__(self):
        """初始化主窗口"""
        super().__init__()
        
        self.setWindowTitle("HDF5 Validator")
        self.resize(1400, 900)
        
        # 初始化变量
        self.hdf5_model = None
        self.current_file_path = None
        self.schema_path = None
        self.current_frame = 0
        self.images_grid_layout = None
        self.current_folder = None
        self.hdf5_files = []
        self.current_file_index = -1
        self.selected_data_key = None  # 当前选中的数据字段（用于随帧更新）
        self.image_windows = {}  # 存储图像窗口 {key: ImageWindow}

        # 压缩/批量设置（可通过设置对话框修改）
        from ..settings import load_settings
        cfg = load_settings()
        self.compress_camera_names = list(cfg.get('compress_camera_names', ['cam_high', 'cam_left_wrist', 'cam_right_wrist']))
        self.batch_workers = int(cfg.get('batch_workers', 4))
        self.retry_threshold = int(cfg.get('retry_threshold', 3))
        self.jpeg_quality = int(cfg.get('jpeg_quality', 70))
        
        # 设置样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QLabel {
                font-size: 12px;
            }
            QListWidget {
                border: 1px solid #ddd;
                border-radius: 4px;
                background-color: white;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 6px 12px;
                border-radius: 4px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #666666;
            }
            QTextEdit {
                border: 1px solid #ddd;
                border-radius: 4px;
                background-color: white;
                font-family: monospace;
            }
            QProgressBar {
                border: 1px solid #ddd;
                border-radius: 4px;
                text-align: center;
                background-color: #f0f0f0;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 3px;
            }
        """)
        
        # 创建中央窗口部件
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        # 创建主布局
        self.main_layout = QHBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(15, 15, 15, 15)
        self.main_layout.setSpacing(15)
        
        # 创建左侧控制面板
        self.create_left_panel()
        
        # 创建右侧显示区域
        self.create_right_panel()
        
        # 创建状态栏
        self.statusBar().showMessage("准备就绪")
        
        # 创建状态栏进度条 - 确保正确初始化
        self.status_progress = QProgressBar()
        self.status_progress.setMinimum(0)
        self.status_progress.setMaximum(100)
        self.status_progress.setValue(0)
        self.status_progress.setFixedWidth(250)
        self.status_progress.setFormat("%p%")
        self.status_progress.setTextVisible(True)  # 显示百分比文本
        self.status_progress.setVisible(False)  # 初始隐藏
        # 添加到状态栏的永久区域（右侧）
        self.statusBar().addPermanentWidget(self.status_progress)
        
        # 创建帧更新定时器
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.next_frame)
    
    def create_left_panel(self):
        """创建左侧控制面板"""
        left_panel = QWidget()
        left_panel.setFixedWidth(300)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        # 文件操作区域
        file_group = QGroupBox("文件操作")
        file_layout = QVBoxLayout(file_group)
        
        # 文件打开按钮
        file_open_layout = QHBoxLayout()
        self.open_file_btn = QPushButton("打开文件")
        self.open_file_btn.clicked.connect(self.open_file)
        self.open_folder_btn = QPushButton("打开文件夹")
        self.open_folder_btn.clicked.connect(self.open_folder)
        file_open_layout.addWidget(self.open_file_btn)
        file_open_layout.addWidget(self.open_folder_btn)
        file_layout.addLayout(file_open_layout)
        
        # 文件列表
        file_list_label = QLabel("文件列表:")
        file_list_label.setStyleSheet("font-weight: bold; margin-top: 5px;")
        file_layout.addWidget(file_list_label)

        # Settings 按钮
        settings_layout = QHBoxLayout()
        self.settings_btn = QPushButton("设置")
        self.settings_btn.clicked.connect(self.open_settings_dialog)
        self.settings_btn.setToolTip('配置相机名称、并发数、重试次数与JPEG质量（支持相机名列表管理与自动检测）')
        settings_layout.addWidget(self.settings_btn)
        settings_layout.addStretch()
        file_layout.addLayout(settings_layout)
        
        self.file_list_widget = QListWidget()
        self.file_list_widget.setMinimumHeight(150)
        self.file_list_widget.itemClicked.connect(self.on_file_selected)
        file_layout.addWidget(self.file_list_widget)
        
        # 文件导航按钮
        file_nav_layout = QHBoxLayout()
        self.prev_file_btn = QPushButton("上一个文件")
        self.prev_file_btn.clicked.connect(self.prev_file)
        self.prev_file_btn.setEnabled(False)
        self.next_file_btn = QPushButton("下一个文件")
        self.next_file_btn.clicked.connect(self.next_file)
        self.next_file_btn.setEnabled(False)
        file_nav_layout.addWidget(self.prev_file_btn)
        file_nav_layout.addWidget(self.next_file_btn)
        file_layout.addLayout(file_nav_layout)
        
        # Schema和验证按钮
        self.open_schema_btn = QPushButton("加载Schema文件")
        self.open_schema_btn.clicked.connect(self.open_schema)
        file_layout.addWidget(self.open_schema_btn)
        
        self.validate_btn = QPushButton("验证文件")
        self.validate_btn.clicked.connect(self.validate_file)
        self.validate_btn.setEnabled(False)
        self.validate_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
        """)
        file_layout.addWidget(self.validate_btn)

        # 压缩按钮 (从 data_tools.compress_dataset 调用)
        self.compress_btn = QPushButton("压缩并保存")
        self.compress_btn.clicked.connect(self.compress_current_file)
        self.compress_btn.setEnabled(False)
        self.compress_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF9800;
            }
            QPushButton:hover {
                background-color: #FB8C00;
            }
        """)
        file_layout.addWidget(self.compress_btn)

        # 批量压缩文件夹按钮
        self.batch_compress_btn = QPushButton("批量压缩文件夹")
        self.batch_compress_btn.clicked.connect(self.compress_folder)
        self.batch_compress_btn.setEnabled(False)
        self.batch_compress_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF6F00;
            }
            QPushButton:hover {
                background-color: #FF5722;
            }
        """)
        file_layout.addWidget(self.batch_compress_btn)
        
        left_layout.addWidget(file_group)
        
        # 数据字段列表
        data_group = QGroupBox("数据字段")
        data_layout = QVBoxLayout(data_group)
        
        self.data_list_widget = QListWidget()
        self.data_list_widget.setMinimumHeight(150)
        self.data_list_widget.itemClicked.connect(self.on_data_selected)
        data_layout.addWidget(self.data_list_widget)
        
        left_layout.addWidget(data_group)
        
        # 图像字段列表
        image_group = QGroupBox("图像字段")
        image_layout = QVBoxLayout(image_group)
        
        self.image_list_widget = QListWidget()
        self.image_list_widget.setMinimumHeight(100)
        image_layout.addWidget(self.image_list_widget)
        
        left_layout.addWidget(image_group)
        
        # 关节状态字段
        joint_group = QGroupBox("关节状态字段")
        joint_layout = QVBoxLayout(joint_group)
        
        self.joint_list_widget = QListWidget()
        self.joint_list_widget.setMinimumHeight(100)
        self.joint_list_widget.itemClicked.connect(self.on_joint_selected)
        joint_layout.addWidget(self.joint_list_widget)
        
        left_layout.addWidget(joint_group)
        
        left_layout.addStretch()
        
        self.main_layout.addWidget(left_panel)
    
    def create_right_panel(self):
        """创建右侧显示区域"""
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(5)
        
        # 创建分割器
        splitter = QSplitter(Qt.Vertical)
        
        # 图像显示区域 - 使用 QGroupBox 包装
        images_group = QGroupBox("图像显示")
        images_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ddd;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        images_layout = QVBoxLayout(images_group)
        images_layout.setContentsMargins(5, 15, 5, 5)
        
        self.images_scroll_area = QScrollArea()
        self.images_scroll_area.setWidgetResizable(True)
        self.images_scroll_area.setMinimumHeight(300)
        
        images_container = QWidget()
        self.images_grid_layout = QGridLayout(images_container)
        self.images_grid_layout.setContentsMargins(5, 5, 5, 5)
        self.images_grid_layout.setSpacing(10)
        
        self.images_scroll_area.setWidget(images_container)
        images_layout.addWidget(self.images_scroll_area)
        splitter.addWidget(images_group)
        
        # 播放控制 - 放在图像显示和数据查看之间
        control_group = QGroupBox("播放控制")
        control_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ddd;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        control_layout = QVBoxLayout(control_group)
        control_layout.setContentsMargins(5, 15, 5, 5)
        
        # 帧进度条（滑块）
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)  # 初始为0，加载文件后会更新
        self.frame_slider.setValue(0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self.on_slider_value_changed)
        self.frame_slider.setFixedHeight(25)
        self.frame_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #999;
                height: 8px;
                background: #ddd;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #4CAF50;
                border: 1px solid #45a049;
                width: 18px;
                height: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QSlider::sub-page:horizontal {
                background: #4CAF50;
                border-radius: 4px;
            }
        """)
        control_layout.addWidget(self.frame_slider)
        
        # 控制按钮和帧标签
        control_bottom_layout = QHBoxLayout()
        
        control_buttons = QHBoxLayout()
        self.prev_frame_btn = QPushButton("上一帧")
        self.prev_frame_btn.clicked.connect(self.prev_frame)
        self.prev_frame_btn.setEnabled(False)
        self.play_btn = QPushButton("播放")
        self.play_btn.clicked.connect(self.toggle_play)
        self.play_btn.setEnabled(False)
        self.next_frame_btn = QPushButton("下一帧")
        self.next_frame_btn.clicked.connect(self.next_frame)
        self.next_frame_btn.setEnabled(False)
        
        control_buttons.addWidget(self.prev_frame_btn)
        control_buttons.addWidget(self.play_btn)
        control_buttons.addWidget(self.next_frame_btn)
        
        self.frame_label = QLabel("帧: 0/0")
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setStyleSheet("font-size: 12px; padding: 5px; min-width: 100px;")
        
        control_bottom_layout.addLayout(control_buttons)
        control_bottom_layout.addStretch()
        control_bottom_layout.addWidget(self.frame_label)
        
        control_layout.addLayout(control_bottom_layout)
        
        splitter.addWidget(control_group)
        
        # 数据显示区域 - 使用 QGroupBox 包装
        data_group = QGroupBox("数据查看")
        data_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ddd;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        data_layout = QVBoxLayout(data_group)
        data_layout.setContentsMargins(5, 15, 5, 5)
        
        self.data_text = QTextEdit()
        self.data_text.setReadOnly(True)
        self.data_text.setMinimumHeight(200)
        data_layout.addWidget(self.data_text)
        splitter.addWidget(data_group)
        
        # 验证结果区域 - 使用 QGroupBox 包装
        validation_group = QGroupBox("验证结果")
        validation_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ddd;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        validation_layout = QVBoxLayout(validation_group)
        validation_layout.setContentsMargins(5, 15, 5, 5)
        
        self.validation_text = QTextEdit()
        self.validation_text.setReadOnly(True)
        self.validation_text.setMinimumHeight(150)
        validation_layout.addWidget(self.validation_text)
        splitter.addWidget(validation_group)
        
        right_layout.addWidget(splitter)
        
        self.main_layout.addWidget(right_panel, 1)
    
    def open_file(self):
        """打开单个HDF5文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开HDF5文件", "", "HDF5文件 (*.hdf5 *.h5);;所有文件 (*)"
        )
        
        if file_path:
            # 清除当前文件夹和文件列表状态
            self.current_folder = None
            self.hdf5_files = []
            self.current_file_index = -1
            self.file_list_widget.clear()
            
            self.load_hdf5_file(file_path)
    
    def open_folder(self):
        """打开文件夹并加载其中的所有HDF5文件"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择包含HDF5文件的文件夹")
        
        if folder_path:
            self.current_folder = folder_path
            self.load_folder_files(folder_path)
    
    def natural_sort_key(self, file_name):
        """实现自然排序的键函数，用于对文件名进行排序"""
        import re
        
        def atoi(text):
            return int(text) if text.isdigit() else text
        
        parts = re.split(r'(\d+)', file_name)
        return [atoi(part) for part in parts]
    
    def load_folder_files(self, folder_path):
        """加载文件夹中的所有HDF5文件"""
        # 显示状态栏进度条
        self.status_progress.setVisible(True)
        self.status_progress.setValue(0)
        self.status_progress.setMaximum(0)  # 不确定总数时设为0
        self.statusBar().showMessage("正在扫描文件夹...")
        QApplication.processEvents()
        # 强制更新UI
        self.statusBar().update()
        
        # 清除之前的文件列表
        self.file_list_widget.clear()
        self.hdf5_files = []
        
        self.statusBar().showMessage("正在查找HDF5文件...")
        QApplication.processEvents()
        
        # 查找文件夹中的所有HDF5文件
        file_names = []
        for file_name in os.listdir(folder_path):
            if (file_name.endswith(('.hdf5', '.h5'))) and (not file_name.startswith('.')):
                file_names.append(file_name)
        
        # 使用自然排序对文件名进行排序
        file_names.sort(key=self.natural_sort_key)
        
        if len(file_names) > 0:
            self.status_progress.setMaximum(len(file_names))
            self.statusBar().showMessage(f"找到 {len(file_names)} 个HDF5文件，正在加载列表...")
            QApplication.processEvents()
            
            # 添加排序后的文件到列表
            for i, file_name in enumerate(file_names):
                file_path = os.path.join(folder_path, file_name)
                self.hdf5_files.append(file_path)
                
                # 添加到列表小部件
                item = QListWidgetItem(file_name)
                item.setToolTip(file_path)
                self.file_list_widget.addItem(item)
                
                self.status_progress.setValue(i + 1)
                if i % 5 == 0:  # 每5个文件更新一次
                    QApplication.processEvents()
        
        self.status_progress.setValue(self.status_progress.maximum())
        self.statusBar().showMessage("扫描完成")
        QApplication.processEvents()
        QTimer.singleShot(500, lambda: self.status_progress.setVisible(False))
        
        # 更新状态栏信息
        if self.hdf5_files:
            self.statusBar().showMessage(f"找到 {len(self.hdf5_files)} 个HDF5文件")
            
            # 默认加载第一个文件
            self.current_file_index = 0
            self.file_list_widget.setCurrentRow(0)
            self.load_hdf5_file(self.hdf5_files[0])
            
            # 启用文件导航按钮
            self.update_file_navigation_buttons()

            # 启用批量压缩按钮（文件夹加载后才启用）
            self.batch_compress_btn.setEnabled(True)
        else:
            self.statusBar().showMessage("文件夹中没有找到HDF5文件")
            QMessageBox.information(self, "提示", "文件夹中没有找到HDF5文件")

    def open_settings_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle('设置 - 压缩/批量')
        form = QFormLayout(dlg)

        from PyQt5.QtWidgets import QListWidget, QHBoxLayout

        # 相机名列表控件，支持添加/删除/自动检测
        cams_list = QListWidget()
        for c in self.compress_camera_names:
            cams_list.addItem(c)

        add_btn = QPushButton('添加')
        remove_btn = QPushButton('删除')
        autodetect_btn = QPushButton('自动检测')

        def on_add():
            text, ok = QFileDialog.getSaveFileName(self, '输入新的相机名（或选择任何文件以输入名称）')
            # 我们只是想要一个短文本输入，利用对话返回的文件名粘取最后一段作为名字
            if ok and text:
                name = text.strip().split('/')[-1]
                if name and all(name != cams_list.item(i).text() for i in range(cams_list.count())):
                    cams_list.addItem(name)

        def on_remove():
            row = cams_list.currentRow()
            if row >= 0:
                cams_list.takeItem(row)

        def on_autodetect():
            detected = []
            try:
                if self.hdf5_model:
                    detected = []
                    for key in self.hdf5_model.get_image_keys():
                        # only add non-depth names
                        if '_depth' not in key:
                            detected.append(key)
                elif self.hdf5_files:
                    # attempt to inspect first file
                    from ..hdf5_model import HDF5Model
                    try:
                        m = HDF5Model(self.hdf5_files[0])
                        detected = [k for k in m.get_image_keys() if '_depth' not in k]
                        m.close()
                    except Exception:
                        detected = []
            except Exception:
                detected = []

            if detected:
                cams_list.clear()
                for c in detected:
                    cams_list.addItem(c)

        add_btn.clicked.connect(on_add)
        remove_btn.clicked.connect(on_remove)
        autodetect_btn.clicked.connect(on_autodetect)

        btns_layout = QHBoxLayout()
        btns_layout.addWidget(add_btn)
        btns_layout.addWidget(remove_btn)
        btns_layout.addWidget(autodetect_btn)

        workers_spin = QSpinBox()
        workers_spin.setMinimum(1)
        workers_spin.setMaximum(64)
        workers_spin.setValue(self.batch_workers)

        retry_spin = QSpinBox()
        retry_spin.setMinimum(0)
        retry_spin.setMaximum(10)
        retry_spin.setValue(self.retry_threshold)

        quality_spin = QSpinBox()
        quality_spin.setMinimum(0)
        quality_spin.setMaximum(100)
        quality_spin.setValue(self.jpeg_quality)

        form.addRow('相机名称列表:', cams_list)
        form.addRow('', btns_layout)
        form.addRow('并发数量(worker):', workers_spin)
        form.addRow('重试次数:', retry_spin)
        form.addRow('JPEG质量(0-100):', quality_spin)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec_() == QDialog.Accepted:
            # read cam names from list widget
            new_cams = [cams_list.item(i).text() for i in range(cams_list.count())]
            # basic validation: non-empty, unique
            new_cams = [c for c in new_cams if c and c.strip()]
            seen = set()
            deduped = []
            for c in new_cams:
                if c not in seen:
                    seen.add(c);
                    deduped.append(c)
            self.compress_camera_names = deduped

            self.batch_workers = workers_spin.value()
            self.retry_threshold = retry_spin.value()
            self.jpeg_quality = quality_spin.value()

            # persist settings
            try:
                from ..settings import save_settings
                save_settings({
                    'compress_camera_names': self.compress_camera_names,
                    'batch_workers': self.batch_workers,
                    'retry_threshold': self.retry_threshold,
                    'jpeg_quality': self.jpeg_quality,
                })
            except Exception:
                pass

            self.statusBar().showMessage('设置已更新')

    
    def load_hdf5_file(self, file_path):
        """加载HDF5文件"""
        try:
            # 显示状态栏进度条
            self.status_progress.setVisible(True)
            self.status_progress.setMinimum(0)
            self.status_progress.setMaximum(100)
            self.status_progress.setValue(0)
            self.statusBar().showMessage("正在加载HDF5文件...")
            QApplication.processEvents()
            
            # 保存当前文件路径
            self.current_file_path = file_path
            
            self.status_progress.setValue(10)
            self.statusBar().showMessage("正在打开文件...")
            QApplication.processEvents()
            
            # 关闭之前的文件
            if self.hdf5_model:
                self.hdf5_model.close()
            
            self.status_progress.setValue(30)
            self.statusBar().showMessage("正在加载HDF5文件...")
            QApplication.processEvents()
            self.statusBar().update()
            
            self.hdf5_model = HDF5Model(file_path)
            
            self.status_progress.setValue(60)
            self.statusBar().showMessage("正在更新界面...")
            QApplication.processEvents()
            self.statusBar().update()
            
            # 更新UI
            self.update_ui_with_model()
            
            self.status_progress.setValue(80)
            self.statusBar().showMessage("正在加载图像...")
            QApplication.processEvents()
            self.statusBar().update()
            
            # 显示第一帧（不显示进度，避免嵌套）
            self.current_frame = 0
            self.display_all_images(show_progress=False)
            self.update_frame_label()
            
            # 如果有选中的数据字段，更新显示
            if self.selected_data_key:
                self.update_data_display(self.selected_data_key)
            
            self.status_progress.setValue(100)
            self.statusBar().showMessage("加载完成")
            QApplication.processEvents()
            self.statusBar().update()
            
            # 延迟隐藏进度条，让用户看到完成状态
            QTimer.singleShot(1000, lambda: self.status_progress.setVisible(False))
            
            # 启用播放控制
            self.prev_frame_btn.setEnabled(True)
            self.play_btn.setEnabled(True)
            self.next_frame_btn.setEnabled(True)
            
            # 更新滑块范围
            total_frames = self.hdf5_model.get_frame_count()
            if total_frames > 0:
                self.frame_slider.setMaximum(total_frames - 1)
                self.frame_slider.setEnabled(True)
                self.frame_slider.setValue(0)
            
            # 如果已有schema，启用验证按钮
            if self.schema_path:
                self.validate_btn.setEnabled(True)
            # 启用压缩按钮（始终允许对当前文件压缩）
            self.compress_btn.setEnabled(True)
            # 更新设置按钮状态
            self.settings_btn.setEnabled(True)
            
            file_name = os.path.basename(file_path)
            QTimer.singleShot(1000, lambda: self.statusBar().showMessage(f"已加载文件: {file_name}"))
            self.setWindowTitle(f"HDF5 Validator - {file_name}")
            
        except Exception as e:
            self.status_progress.setVisible(False)
            QMessageBox.critical(self, "错误", f"无法加载HDF5文件: {e}")
            self.statusBar().showMessage("文件加载失败")
    
    def on_file_selected(self, item):
        """当文件列表中的文件被选中时的处理函数"""
        file_path = item.toolTip()
        index = self.file_list_widget.row(item)
        
        # 更新当前文件索引
        self.current_file_index = index
        
        # 加载选中的文件
        self.load_hdf5_file(file_path)
        
        # 更新文件导航按钮状态
        self.update_file_navigation_buttons()
    
    def prev_file(self):
        """加载上一个文件"""
        if self.current_file_index > 0:
            self.current_file_index -= 1
            self.file_list_widget.setCurrentRow(self.current_file_index)
            self.load_hdf5_file(self.hdf5_files[self.current_file_index])
            self.update_file_navigation_buttons()
    
    def next_file(self):
        """加载下一个文件"""
        if self.current_file_index < len(self.hdf5_files) - 1:
            self.current_file_index += 1
            self.file_list_widget.setCurrentRow(self.current_file_index)
            self.load_hdf5_file(self.hdf5_files[self.current_file_index])
            self.update_file_navigation_buttons()
    
    def update_file_navigation_buttons(self):
        """更新文件导航按钮的启用状态"""
        self.prev_file_btn.setEnabled(self.current_file_index > 0 and len(self.hdf5_files) > 0)
        self.next_file_btn.setEnabled(self.current_file_index < len(self.hdf5_files) - 1 and len(self.hdf5_files) > 0)
    
    def open_schema(self):
        """打开Schema文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开Schema文件", "", "YAML文件 (*.yaml *.yml);;所有文件 (*)"
        )
        
        if file_path:
            self.schema_path = file_path
            schema_name = os.path.basename(file_path)
            self.statusBar().showMessage(f"已加载Schema: {schema_name}")
            
            # 如果已加载HDF5文件，启用验证按钮
            if self.hdf5_model:
                self.validate_btn.setEnabled(True)
    
    def validate_file(self):
        """验证HDF5文件"""
        if not self.hdf5_model:
            QMessageBox.warning(self, "警告", "请先打开HDF5文件")
            return
        
        if not self.schema_path:
            QMessageBox.warning(self, "警告", "请先加载Schema文件")
            return
        
        try:
            # 显示状态栏进度条
            self.status_progress.setVisible(True)
            self.status_progress.setValue(0)
            self.status_progress.setMaximum(100)
            self.statusBar().showMessage("正在验证文件...")
            QApplication.processEvents()
            # 强制更新UI
            self.statusBar().update()
            
            self.status_progress.setValue(10)
            self.statusBar().showMessage("正在加载Schema文件...")
            QApplication.processEvents()
            
            self.status_progress.setValue(30)
            self.statusBar().showMessage("正在验证文件结构...")
            QApplication.processEvents()
            
            is_valid, errors = validate_hdf5(self.current_file_path, self.schema_path)
            
            self.status_progress.setValue(80)
            self.statusBar().showMessage("正在生成验证报告...")
            QApplication.processEvents()
            
            # 显示验证结果
            result_text = "验证结果:\n"
            result_text += "=" * 50 + "\n"
            
            if is_valid:
                result_text += "✅ 验证通过！文件符合Schema要求。\n"
            else:
                result_text += "❌ 验证失败！发现以下问题:\n\n"
                for i, error in enumerate(errors, 1):
                    result_text += f"{i}. {error}\n"
            
            self.validation_text.setText(result_text)
            
            self.status_progress.setValue(100)
            self.statusBar().showMessage("验证完成")
            QApplication.processEvents()
            
            # 更新状态栏
            if is_valid:
                self.statusBar().showMessage("验证通过")
            else:
                self.statusBar().showMessage(f"验证失败: 发现 {len(errors)} 个问题")
            
            # 延迟隐藏进度条
            QTimer.singleShot(500, lambda: self.status_progress.setVisible(False))
            
            # 显示消息框
            if is_valid:
                QMessageBox.information(self, "验证结果", "✅ 文件验证通过！")
            else:
                QMessageBox.warning(self, "验证结果", 
                                  f"❌ 验证失败！\n\n发现 {len(errors)} 个问题。\n\n请查看验证结果区域了解详情。")
        
        except Exception as e:
            self.status_progress.setVisible(False)
            QMessageBox.critical(self, "错误", f"验证过程中发生错误: {e}")
            self.statusBar().showMessage("验证失败")

    def compress_current_file(self):
        """对当前打开的 HDF5 文件执行压缩并保存到用户指定路径。支持进度回调。"""
        if not self.current_file_path:
            QMessageBox.warning(self, "警告", "请先打开一个 HDF5 文件再执行压缩")
            return

        default_name = os.path.splitext(os.path.basename(self.current_file_path))[0] + "_compressed.hdf5"
        default_dir = os.path.dirname(self.current_file_path)
        output_path, _ = QFileDialog.getSaveFileName(self, "选择输出压缩文件", os.path.join(default_dir, default_name), "HDF5文件 (*.hdf5 *.h5);;所有文件 (*)")
        if not output_path:
            return

        # 更新 UI
        self.compress_btn.setEnabled(False)
        self.status_progress.setVisible(True)
        self.status_progress.setMaximum(100)
        self.status_progress.setValue(0)
        self.statusBar().showMessage("正在压缩并保存文件...")
        QApplication.processEvents()

        def progress_cb(frac, message):
            pct = int(frac * 100)
            QTimer.singleShot(0, lambda p=pct, m=message: self._update_progress_and_message(p, m))

        def _worker():
            try:
                compress_dataset(self.current_file_path, output_path, jpeg_quality=self.jpeg_quality, progress_callback=progress_cb)
                QTimer.singleShot(0, lambda: self.on_compress_finished(output_path, True, None))
            except Exception as ex:
                QTimer.singleShot(0, lambda: self.on_compress_finished(output_path, False, str(ex)))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def _update_progress_and_message(self, value, message):
        # value may be absolute units (e.g., 0..100) or extended (0..num_files*100)
        maxv = self.status_progress.maximum() if self.status_progress.maximum() > 0 else 100
        v = min(maxv, max(0, int(value)))
        self.status_progress.setValue(v)
        # use a float percentage with one decimal to avoid integer truncation showing "0%" for small progress
        float_pct = (v * 100.0) / maxv if maxv > 0 else 0.0
        pct_str = f"{float_pct:.1f}%"
        self.statusBar().showMessage(f"压缩: {message} ({pct_str})")
    def on_compress_finished(self, output_path: str, success: bool, msg: str | None):
        # 恢复 UI
        self.compress_btn.setEnabled(True)
        self.status_progress.setVisible(False)
        self.status_progress.setMaximum(100)
        if success:
            QMessageBox.information(self, "压缩完成", f"压缩文件已保存到:\n{output_path}")
            self.statusBar().showMessage(f"压缩完成: {os.path.basename(output_path)}")
        else:
            QMessageBox.critical(self, "压缩失败", f"压缩过程中发生错误: {msg}")
            self.statusBar().showMessage("压缩失败")

    def compress_folder(self):
        """批量压缩一个文件夹中的所有 HDF5 文件（递归查找）。"""
        # 优先使用当前已打开的文件夹
        if self.current_folder:
            folder = self.current_folder
        else:
            folder = QFileDialog.getExistingDirectory(self, "选择要压缩的数据文件夹")
            if not folder:
                return

        # 选择输出目录
        default_out = folder.rstrip(os.sep) + "_compressed"
        out_dir = QFileDialog.getExistingDirectory(self, "选择输出目录（将保存压缩文件）", default_out)
        if not out_dir:
            return

        # 查找 hdf5 文件
        hdf5_files = find_all_hdf5(folder)
        if not hdf5_files:
            QMessageBox.information(self, "提示", "未找到任何 HDF5 文件")
            return

        # UI 更新
        self.batch_compress_btn.setEnabled(False)
        self.status_progress.setVisible(True)
        # 使用更细粒度的整体进度：每个文件细分为 100 单位，便于显示单文件内部进度
        num_files = len(hdf5_files)
        self.status_progress.setMaximum(num_files * 100)
        self.status_progress.setValue(0)
        self.statusBar().showMessage(f"正在压缩 {num_files} 个文件...")
        QApplication.processEvents()

        # 并行压缩
        def make_progress_cb(file_idx, num_files):
            def _cb(frac, message):
                # 将单文件进度映射到总体进度（每文件 0..100）
                local_pct = max(0, min(100, int(frac * 100)))
                overall_count = file_idx * 100 + local_pct
                # cap
                overall_count = min(num_files * 100, overall_count)
                QTimer.singleShot(0, lambda c=overall_count, m=message: self._update_progress_and_message(c, m))
            return _cb

        def _worker():
            failed_files = []
            num_files = len(hdf5_files)

            def compress_one(src_idx, src):
                basename = os.path.basename(src)
                dst = os.path.join(out_dir, basename)
                # 检查相机字段
                if not check_cam_name(src, self.compress_camera_names):
                    return (src, False, 'missing camera fields')

                # 尝试压缩并校验（可重试）
                ok = False
                last_err = None
                for attempt in range(self.retry_threshold):
                    try:
                        progress_cb = make_progress_cb(src_idx, num_files)
                        compress_dataset(src, dst, jpeg_quality=self.jpeg_quality, progress_callback=progress_cb)
                        if check_image_decoding(dst, camera_names=self.compress_camera_names):
                            ok = True
                            break
                        else:
                            last_err = 'decoding failed'
                    except Exception as e:
                        last_err = str(e)
                if not ok:
                    try:
                        os.remove(dst)
                    except Exception:
                        pass
                    return (src, False, last_err or 'unknown')
                return (src, True, None)

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.batch_workers) as ex:
                futures = {ex.submit(compress_one, idx, src): (idx, src) for idx, src in enumerate(hdf5_files)}
                for fut in concurrent.futures.as_completed(futures):
                    idx, src = futures[fut]
                    try:
                        src_path, ok, reason = fut.result()
                        if not ok:
                            failed_files.append((src_path, reason))
                        QTimer.singleShot(0, lambda s=src_path: self.statusBar().showMessage(f"处理完成: {os.path.basename(s)}"))
                    except Exception as e:
                        failed_files.append((src, str(e)))
                        QTimer.singleShot(0, lambda s=src: self.statusBar().showMessage(f"错误: {os.path.basename(s)}"))

            QTimer.singleShot(0, lambda: self.on_batch_compress_finished(out_dir, failed_files))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def on_batch_compress_finished(self, out_dir: str, failed_files: list):
        # 恢复 UI
        self.batch_compress_btn.setEnabled(True)
        self.status_progress.setVisible(False)
        self.status_progress.setMaximum(100)

        if not failed_files:
            QMessageBox.information(self, "批量压缩完成", f"所有文件已成功压缩并保存到:\n{out_dir}")
            self.statusBar().showMessage("批量压缩完成")
        else:
            msg = f"部分文件压缩失败 ({len(failed_files)}):\n"
            for f, reason in failed_files[:10]:
                msg += f" - {os.path.basename(f)}: {reason}\n"
            if len(failed_files) > 10:
                msg += f" ... and {len(failed_files)-10} more\n"
            QMessageBox.warning(self, "批量压缩完成（有失败）", msg)
            self.statusBar().showMessage(f"批量压缩完成，失败 {len(failed_files)} 个文件")
    
    def update_ui_with_model(self):
        """使用模型数据更新UI"""
        if not self.hdf5_model:
            return
        
        # 更新数据字段列表
        self.data_list_widget.clear()
        data_keys = self.hdf5_model.get_data_keys()
        for key in data_keys:
            self.data_list_widget.addItem(key)
        
        # 更新图像字段列表
        self.image_list_widget.clear()
        image_keys = self.hdf5_model.get_image_keys()
        for key in image_keys:
            self.image_list_widget.addItem(key)
        
        # 更新关节状态字段列表
        self.joint_list_widget.clear()
        joint_keys = self.hdf5_model.get_joint_state_keys()
        for key in joint_keys:
            self.joint_list_widget.addItem(key)
        
        # 更新帧滑块范围
        total_frames = self.hdf5_model.get_frame_count()
        if total_frames > 0:
            self.frame_slider.setMaximum(total_frames - 1)
            self.frame_slider.setEnabled(True)
            self.frame_slider.setValue(0)
    
    def display_all_images(self, show_progress=True):
        """显示当前帧的所有图像"""
        if not self.hdf5_model or self.images_grid_layout is None:
            return
        
        # 清除之前的图像
        self.clear_image_grid()
        
        image_keys = self.hdf5_model.get_image_keys()
        
        if not image_keys:
            return
        
        # 如果图像数量较多，显示状态栏进度条
        if show_progress and len(image_keys) > 3:
            self.status_progress.setVisible(True)
            self.status_progress.setMaximum(len(image_keys))
            self.status_progress.setValue(0)
            self.statusBar().showMessage("正在加载图像...")
            QApplication.processEvents()
        
        # 获取滚动区域的可用大小
        scroll_area_size = self.images_scroll_area.size()
        available_width = scroll_area_size.width() - 40
        available_height = scroll_area_size.height() - 40
        
        num_images = len(image_keys)
        max_image_width = max(200, (available_width - num_images * 15) // num_images)
        max_image_height = max(150, available_height - 50)
        
        # 为每个图像键创建并显示图像
        for i, key in enumerate(image_keys):
            if show_progress and len(image_keys) > 3:
                self.status_progress.setValue(i)
                self.statusBar().showMessage(f"正在加载图像 {i+1}/{num_images}: {key}")
                QApplication.processEvents()
            
            image_data = self.hdf5_model.get_image(key, self.current_frame)
            
            if image_data is not None:
                image_container = QWidget()
                image_layout = QVBoxLayout(image_container)
                image_layout.setContentsMargins(5, 5, 5, 5)
                image_layout.setSpacing(5)
                
                title_label = QLabel(key)
                title_label.setAlignment(Qt.AlignCenter)
                title_label.setStyleSheet("font-weight: bold; color: #333; font-size: 12px;")
                title_label.setMaximumHeight(25)
                
                image_label = QLabel()
                image_label.setAlignment(Qt.AlignCenter)
                # 初始设置，实际大小会在display_image_in_label中根据图像调整
                image_label.setMinimumSize(max_image_width, 150)
                image_label.setMaximumSize(max_image_width, 16777215)  # 允许高度自适应
                image_label.setStyleSheet("""
                    QLabel {
                        border: 1px solid #ddd;
                        border-radius: 4px;
                        background-color: white;
                    }
                """)
                
                # 存储图像键用于双击放大
                image_label.image_key = key
                
                # 创建双击事件处理方法
                def create_double_click_handler(k):
                    def handler(event):
                        # 重新获取当前帧的图像数据
                        if self.hdf5_model:
                            current_img = self.hdf5_model.get_image(k, self.current_frame)
                            self.on_image_double_clicked(k, current_img)
                    return handler
                
                image_label.mouseDoubleClickEvent = create_double_click_handler(key)
                
                # 添加鼠标悬停提示
                image_label.setToolTip(f"双击放大: {key}\n当前帧: {self.current_frame}")
                
                image_layout.addWidget(title_label)
                image_layout.addWidget(image_label, 1)
                
                self.images_grid_layout.addWidget(image_container, 0, i)
                
                self.display_image_in_label(image_data, image_label, max_image_width)
        
        if show_progress and len(image_keys) > 3:
            self.status_progress.setValue(len(image_keys))
            self.statusBar().showMessage("图像加载完成")
            QApplication.processEvents()
            QTimer.singleShot(300, lambda: self.status_progress.setVisible(False))
        
        # 设置网格布局的拉伸因子
        for col in range(num_images):
            self.images_grid_layout.setColumnStretch(col, 1)
        self.images_grid_layout.setRowStretch(0, 1)
    
    def clear_image_grid(self):
        """清除图像网格中的所有图像"""
        if self.images_grid_layout is None:
            return
        
        while self.images_grid_layout.count():
            item = self.images_grid_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
    
    def display_image_in_label(self, image_data, label, max_width=None):
        """在标签中显示图像"""
        if image_data is None:
            label.clear()
            label.setText("无图像数据")
            return
        
        if len(image_data.shape) != 3:
            label.clear()
            label.setText(f"无效的图像数据\n维度: {image_data.shape}")
            return
        
        height, width, channels = image_data.shape
        bytes_per_line = channels * width
        
        if channels == 3:
            format = QImage.Format_RGB888
        elif channels == 4:
            format = QImage.Format_RGBA8888
        else:
            label.clear()
            label.setText(f"不支持的通道数: {channels}")
            return
        
        if not image_data.flags['C_CONTIGUOUS']:
            image_data = np.ascontiguousarray(image_data)
        
        q_image = QImage(image_data.data, width, height, bytes_per_line, format)
        pixmap = QPixmap.fromImage(q_image)
        
        # 获取标签的可用大小
        label_size = label.size()
        
        # 确定可用宽度
        if max_width:
            available_width = max(50, max_width - 10)
        elif label_size.width() > 1:
            available_width = max(50, label_size.width() - 10)
        else:
            available_width = 300  # 默认宽度
        
        # 计算保持宽高比的缩放尺寸
        aspect_ratio = height / width if width > 0 else 1
        scaled_height = int(available_width * aspect_ratio)
        
        # 确保最小高度
        scaled_height = max(150, scaled_height)
        
        # 缩放图像
        scaled_pixmap = pixmap.scaled(
            available_width,
            scaled_height,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        label.setPixmap(scaled_pixmap)
        label.setText("")
        
        # 更新标签大小以适应图像（保持宽度，高度自适应）
        label.setMinimumSize(available_width, scaled_height)
        # 设置最大尺寸，允许高度自适应但限制宽度
        if max_width:
            label.setMaximumWidth(max_width)
        label.setMaximumHeight(16777215)  # 允许高度自适应
    
    def on_image_double_clicked(self, key, image_data):
        """处理图像双击事件，打开放大窗口"""
        if image_data is None:
            return
        
        # 如果窗口已存在，更新图像；否则创建新窗口
        if key in self.image_windows:
            window = self.image_windows[key]
            if window.isVisible():
                window.set_image(image_data)
                window.raise_()  # 将窗口置于最前
                window.activateWindow()
            else:
                window.set_image(image_data)
                window.show()
        else:
            # 创建新的图像窗口
            window = ImageWindow(f"图像放大: {key}", self)
            window.set_image(image_data)
            window.show()
            self.image_windows[key] = window
    
    def update_data_display(self, key):
        """更新数据显示（内部方法，可被帧变化调用）"""
        if not self.hdf5_model:
            return
        
        data = self.hdf5_model.get_data(key, self.current_frame)
        info = self.hdf5_model.get_data_info(key)
        
        # 格式化显示
        display_text = f"字段: {key}\n"
        display_text += "=" * 50 + "\n"
        display_text += f"形状: {info.get('shape', '未知')}\n"
        display_text += f"数据类型: {info.get('dtype', '未知')}\n"
        display_text += f"维度数: {info.get('dims', '未知')}\n"
        display_text += f"大小: {info.get('size', '未知')}\n"
        display_text += f"当前帧: {self.current_frame}\n"
        display_text += "\n当前帧数据:\n"
        display_text += "-" * 50 + "\n"
        
        if data is not None:
            if isinstance(data, np.ndarray):
                if data.size > 100:
                    display_text += f"数组太大，仅显示形状: {data.shape}\n"
                    display_text += f"数据类型: {data.dtype}\n"
                    display_text += f"最小值: {np.min(data)}\n"
                    display_text += f"最大值: {np.max(data)}\n"
                    display_text += f"平均值: {np.mean(data):.4f}\n"
                else:
                    display_text += str(data)
            else:
                display_text += str(data)
        else:
            display_text += "无数据"
        
        self.data_text.setText(display_text)
    
    def on_data_selected(self, item):
        """处理数据字段选择"""
        if not self.hdf5_model:
            return
        
        key = item.text()
        self.selected_data_key = key  # 保存选中的字段
        self.update_data_display(key)
    
    def on_joint_selected(self, item):
        """处理关节状态字段选择"""
        if not self.hdf5_model:
            return
        
        key = item.text()
        self.selected_data_key = key  # 保存选中的字段
        self.update_data_display(key)
    
    def prev_frame(self):
        """上一帧"""
        if self.hdf5_model and self.current_frame > 0:
            self.current_frame -= 1
            self.display_all_images(show_progress=False)
            self.update_frame_label()
            # 更新所有图像窗口
            self.update_image_windows()
            # 如果有选中的数据字段，更新数据显示
            if self.selected_data_key:
                self.update_data_display(self.selected_data_key)
    
    def next_frame(self):
        """下一帧"""
        if self.hdf5_model and self.current_frame < self.hdf5_model.get_frame_count() - 1:
            self.current_frame += 1
            self.display_all_images(show_progress=False)
            self.update_frame_label()
            # 更新所有图像窗口
            self.update_image_windows()
            # 如果有选中的数据字段，更新数据显示
            if self.selected_data_key:
                self.update_data_display(self.selected_data_key)
    
    def update_image_windows(self):
        """更新所有打开的图像窗口"""
        if not self.hdf5_model:
            return
        
        for key, window in self.image_windows.items():
            if window.isVisible():
                image_data = self.hdf5_model.get_image(key, self.current_frame)
                if image_data is not None:
                    window.set_image(image_data)
    
    def toggle_play(self):
        """切换播放/暂停"""
        if self.frame_timer.isActive():
            self.frame_timer.stop()
            self.play_btn.setText("播放")
        else:
            if self.hdf5_model:
                self.frame_timer.start(100)  # 100ms间隔，约10fps
                self.play_btn.setText("暂停")
    
    def on_slider_value_changed(self, value: int):
        """处理滑块值变化"""
        if not self.hdf5_model:
            return
        
        # 更新当前帧
        old_frame = self.current_frame
        self.current_frame = value
        
        # 如果帧实际变化，更新显示
        if old_frame != self.current_frame:
            self.display_all_images(show_progress=False)
            self.update_frame_label()
            # 如果有选中的数据字段，更新数据显示
            if self.selected_data_key:
                self.update_data_display(self.selected_data_key)
    
    def update_frame_label(self):
        """更新帧标签和滑块"""
        if self.hdf5_model:
            total = self.hdf5_model.get_frame_count()
            self.frame_label.setText(f"帧: {self.current_frame}/{total - 1}")
            
            # 更新滑块位置（避免循环触发）
            if self.frame_slider.value() != self.current_frame:
                self.frame_slider.blockSignals(True)
                self.frame_slider.setValue(self.current_frame)
                self.frame_slider.blockSignals(False)
    
    def closeEvent(self, event):
        """处理窗口关闭事件"""
        if self.frame_timer.isActive():
            self.frame_timer.stop()
        
        # 关闭所有图像窗口
        for window in self.image_windows.values():
            window.close()
        self.image_windows.clear()
        
        if self.hdf5_model:
            self.hdf5_model.close()
        
        event.accept()
