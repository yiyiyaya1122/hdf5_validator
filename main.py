#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HDF5验证器主程序入口
"""
import sys
import os

# 添加src目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QTextCodec, QLocale, QCoreApplication

from hdf5_validator.gui import MainWindow


def setup_locale():
    """设置应用程序语言环境"""
    locale = QLocale(QLocale.Chinese, QLocale.China)
    QLocale.setDefault(locale)
    QTextCodec.setCodecForLocale(QTextCodec.codecForName("UTF-8"))


def main():
    """主函数"""
    app = QApplication(sys.argv)
    
    setup_locale()
    app.setStyle("Fusion")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
