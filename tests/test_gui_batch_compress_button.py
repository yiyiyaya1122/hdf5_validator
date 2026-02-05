import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from PyQt5.QtWidgets import QApplication
from hdf5_validator.gui.main_window import MainWindow


def test_batch_compress_button_presence():
    app_created = False
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app_created = True

    w = MainWindow()
    assert hasattr(w, 'batch_compress_btn')
    assert not w.batch_compress_btn.isEnabled()
    w.close()
    if app_created:
        app.quit()
