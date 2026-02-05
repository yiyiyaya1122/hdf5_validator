import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from PyQt5.QtWidgets import QApplication
from hdf5_validator.gui.main_window import MainWindow


def test_settings_button_presence():
    app_created = False
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app_created = True

    w = MainWindow()
    assert hasattr(w, 'settings_btn')
    assert hasattr(w, 'compress_camera_names')
    assert hasattr(w, 'batch_workers')
    assert hasattr(w, 'retry_threshold')
    assert hasattr(w, 'jpeg_quality')
    # defaults sanity
    assert isinstance(w.compress_camera_names, list)
    assert w.batch_workers >= 1
    w.close()
    if app_created:
        app.quit()
