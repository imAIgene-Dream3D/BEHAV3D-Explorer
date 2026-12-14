"""Metadata Builder save must leave the files ready to convert."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import tifffile
from qtpy.QtWidgets import QApplication, QMessageBox

from behav3d.napari._data_preparation import DataPreparationTab


class DimOrderAfterSaveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)
        image = self.out / "stack.tif"
        tifffile.imwrite(image, np.zeros((3, 8, 8), dtype=np.uint8))

        self.tab = DataPreparationTab()
        self.tab.output_dir_edit.setText(str(self.out))
        self.tab.builder_grp.setChecked(True)
        self.tab.n_immune_spin.setValue(1)
        self.tab._on_configure_cell_types(force=True)
        self.tab._btn_create_forms.click()
        form = self.tab._sample_forms[0]
        form["basic"]["sample_name"].setText("s1")
        form["basic"]["well"].setText("A1")
        form["basic"]["raw_image_path"].setText(str(image))
        form["cell_types"]["tcell"]["line"].setText("d1")

    def tearDown(self):
        self.tab.deleteLater()
        self._tmp.cleanup()

    def _save(self):
        with mock.patch.object(QMessageBox, "warning") as warning:
            self.assertTrue(self.tab._on_save_metadata())
        warning.assert_not_called()

    def test_save_fills_dim_order_table(self):
        self._save()

        self.assertEqual(self.tab.dim_table.rowCount(), 1)

    def test_saving_dim_order_writes_it_for_every_sample(self):
        self._save()
        self.tab._save_dim_order()

        saved = pd.read_csv(self.out / "metadata.csv")
        self.assertEqual(list(saved["dimension_order"]), ["TCZYX"])

    def test_conversion_fills_a_stale_table_first(self):
        self._save()
        self.tab.dim_table.setRowCount(0)

        with mock.patch.object(self.tab, "_start_zarr_conversion") as start:
            self.tab._on_convert_zarr()

        start.assert_called_once()
        self.assertEqual(list(self.tab.metadata["dimension_order"]), ["TCZYX"])

    def test_overview_table_cannot_be_squeezed_below_its_rows(self):
        self._save()

        table = self.tab.metadata_table
        needed = table.horizontalHeader().sizeHint().height() + table.rowHeight(0)
        self.assertGreaterEqual(table.minimumHeight(), needed)


if __name__ == "__main__":
    unittest.main()
