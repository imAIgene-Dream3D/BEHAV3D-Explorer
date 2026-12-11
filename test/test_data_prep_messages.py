"""Long file paths in messages must wrap, not widen the plugin."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtWidgets import QApplication

from behav3d.napari._data_preparation import _WrappingLabel

app = QApplication.instance() or QApplication([])

_PATH = "E:\\imaging\\" + "very_long_experiment_name_" * 12 + "\\image.zarr"


def test_a_long_path_wraps_instead_of_widening_the_panel():
    label = _WrappingLabel()
    label.setText(f"❌ The path does not exist: '{_PATH}'")

    assert label.minimumSizeHint().width() < 300
    assert label.heightForWidth(400) > 2 * label.fontMetrics().height()
    assert _PATH in label.toolTip()  # the untouched path, to read or compare
