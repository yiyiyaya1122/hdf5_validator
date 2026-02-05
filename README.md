# hdf5-validator

**轻量的 HDF5 结构验证工具** 🔧

这是一个参考 `hdf5_viewer` 的轻量库，用来读取 HDF5 文件并根据用户定义的 schema 检查文件结构与数据格式，以便自动化检测数据正确性（存在性、shape、dtype、attributes）。

## 功能 ✅

### 命令行功能
- 读取并打印 HDF5 结构
- 基于 YAML/JSON schema 验证 group/dataset/attribute
- 命令行工具：`hdf5-validate`（传入 h5 文件 + schema）
- 返回详细的错误报告并以非零退出码表示失败

### GUI 功能（新增）
- **打开HDF5文件**：可视化浏览HDF5文件内容
- **显示图像帧**：支持多相机图像同时显示，支持压缩和非压缩图像
- **查看关节状态数据**：自动识别并显示关节状态相关数据字段
- **数据验证**：加载Schema文件并验证HDF5文件是否符合要求的数据格式
- **帧播放控制**：支持逐帧浏览和自动播放
- **进度条显示**：在文件加载、验证过程和图像加载时显示实时进度

## 快速开始 💡

### 1. 安装依赖

```bash
conda create -n hdf5_validator python=3.10
conda activate hdf5_validator
pip install -r requirements.txt
```

### 2. 使用GUI界面（推荐）

```bash
python main.py
```

GUI界面提供以下功能：
- 点击"打开HDF5文件"选择要验证的HDF5文件
- 点击"加载Schema文件"选择验证规则文件（YAML格式）
- 点击"验证文件"执行验证，结果会显示在验证结果区域
- 在左侧面板可以查看所有数据字段、图像字段和关节状态字段
- 点击数据字段可以查看该字段的详细信息
- 使用播放控制按钮可以浏览不同帧的图像和数据

### 3. 使用命令行验证

```bash
python -m hdf5_validator.cli validate sample.h5 schema.yaml
```

### 新增的数据处理子命令（来自 data_deal 项目）

- `find <dir>`: 在目录下查找 `.hdf5` 文件
- `check-images <file|dir>`: 校验图像是否可被解码
- `compress <input> <output> [--quality N]`: 将 images 用 JPEG 压缩写回新的 HDF5
- `filter-frame-length <dir> [--std N]`: 按帧长度统计筛选异常
- `print-structure <file>`: 打印 HDF5 结构（JSON）
- `embed-annotation <input_json> <output_pkl> [--model XXX]`: 将注释转为嵌入（需要 transformers/torch）

例如：

```bash
python -m hdf5_validator.cli find /data/my_datasets
python -m hdf5_validator.cli check-images /data/my_datasets
python -m hdf5_validator.cli compress /path/in.hdf5 /path/out.hdf5 --quality 80
```

### 4. 在 Python 中调用

```py
from hdf5_validator.reader import get_structure
from hdf5_validator.validator import validate_hdf5

structure = get_structure('sample.h5')
valid, errors = validate_hdf5('sample.h5', 'schema.yaml')
```

---

更多用法请参考 `TUTORIAL.md`（示例 schema 已包含在 `examples/`）。
