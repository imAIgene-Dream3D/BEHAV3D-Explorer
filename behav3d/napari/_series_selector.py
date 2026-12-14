"""Choosing images inside a multi-image (.lif) file in the Metadata Builder."""
import re
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from behav3d.io.formats.liff import list_liff_series

_LIF_SUFFIXES = (".lif", ".liff")


def is_lif_path(path) -> bool:
    return str(path).strip().lower().endswith(_LIF_SUFFIXES)


def sample_name_from_series(series_name: str) -> str:
    """Image name turned into a sample name that is safe for folder names."""
    name = re.sub(r"[^0-9A-Za-z_-]+", "_", str(series_name))
    return re.sub(r"_+", "_", name).strip("_") or "image"


def with_series_values(series: list) -> list:
    """
    Add ``value``, what goes into ``image_series``: the image name, or its
    index when the file has several images with that name.
    """
    names = [info["name"] for info in series]
    return [
        {**info, "value": info["name"] if names.count(info["name"]) == 1 else str(info["index"])}
        for info in series
    ]


# ── Deleting originals after conversion ─────────────────────────────────────

def _series_name(value, names: list):
    """The image name a row's ``image_series`` points to."""
    if value in (None, ""):
        return names[0] if names else None
    text = str(value)
    if text not in names and text.isdigit() and int(text) < len(names):
        return names[int(text)]
    return text


def merge_shared_originals(originals_map: list, candidates: list, log) -> list:
    """
    Offer each original file once. A file is kept when any sample using it did
    not convert, or when a .lif holds images that no sample uses (deleting it
    would lose them).
    """
    converted = {c["sample"] for c in candidates}
    by_path: dict = {}
    for candidate in candidates:
        by_path.setdefault(Path(candidate["path"]), []).append(candidate)

    merged = []
    for path, group in by_path.items():
        users = [e for e in originals_map if e.get("original") and Path(e["original"]) == path]
        if any(e["sample"] not in converted for e in users):
            log(f"⚠ Keeping {path.name}: not every sample that uses it was converted.")
            continue
        if is_lif_path(path):
            try:
                names = [s["name"] for s in list_liff_series(path)]
            except Exception as exc:
                log(f"⚠ Keeping {path.name}: could not list its images ({exc}).")
                continue
            unused = set(names) - {_series_name(e.get("series"), names) for e in users}
            if unused:
                log(f"⚠ Keeping {path.name}: {len(unused)} image(s) in it are not used by any sample.")
                continue
        merged.append({**group[0], "sample": ", ".join(c["sample"] for c in group)})
    return merged


# ── Reading and writing a sample form ───────────────────────────────────────

def _widget_value(widget):
    if isinstance(widget, SeriesPicker):
        return widget.value()
    if isinstance(widget, QLineEdit):
        return widget.text()
    if isinstance(widget, QComboBox):
        return widget.currentText()
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        return widget.value()
    raise TypeError(f"Unsupported form widget: {type(widget).__name__}")


def set_widget_value(widget, value) -> None:
    if isinstance(widget, SeriesPicker):
        widget.select(value)
    elif isinstance(widget, QLineEdit):
        widget.setText(str(value))
    elif isinstance(widget, QComboBox):
        widget.setCurrentText(str(value))
    elif isinstance(widget, QSpinBox):
        widget.setValue(int(value))
    elif isinstance(widget, QDoubleSpinBox):
        widget.setValue(float(value))


def read_form_state(form: dict) -> dict:
    return {
        "basic": {k: _widget_value(w) for k, w in form["basic"].items()},
        "dead_channel": {k: _widget_value(w) for k, w in form["dead_channel"].items()},
        "cell_types": {
            ct: {k: _widget_value(w) for k, w in fields.items()}
            for ct, fields in form["cell_types"].items()
        },
    }


def write_form_state(form: dict, state: dict) -> None:
    # "basic" keeps insertion order: the path is set before the series list,
    # and the series before the pixel sizes (so saved sizes win).
    for key, widget in form["basic"].items():
        set_widget_value(widget, state["basic"][key])
    for key, widget in form["dead_channel"].items():
        set_widget_value(widget, state["dead_channel"][key])
    for ct, fields in form["cell_types"].items():
        for key, widget in fields.items():
            widget.setText(state["cell_types"][ct][key])


# ── Widgets ────────────────────────────────────────────────────────────────

class SeriesPicker(QWidget):
    """"Series" drop-down plus the "Add series as samples" button."""

    def __init__(self, on_series_chosen, on_expand, log, parent=None):
        super().__init__(parent)
        self._on_series_chosen = on_series_chosen
        self._log = log
        self._series: list = []
        self._path = ""

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox()
        self.combo.setToolTip("Which image of the .lif file this sample uses.")
        self.combo.activated.connect(self._emit_chosen)
        lay.addWidget(self.combo, stretch=1)
        self.button = QPushButton("Add series as samples")
        self.button.clicked.connect(lambda: on_expand(self))
        lay.addWidget(self.button)

    @property
    def currentTextChanged(self):  # lets the builder mark itself as edited
        return self.combo.currentTextChanged

    def series(self) -> list:
        return list(self._series)

    def value(self) -> str:
        return self.combo.currentData() or ""

    def set_path(self, path: str) -> None:
        """Refresh the list for a new image path (empty for non-.lif files)."""
        path = str(path).strip().strip('"').strip("'")
        if path == self._path:
            return
        self._path = path
        self._series = []
        self.combo.clear()
        if is_lif_path(path) and Path(path).is_file():
            try:
                self._series = with_series_values(list_liff_series(path))
            except Exception as exc:
                self._log(f"⚠️ Could not read the images in {Path(path).name}: {exc}")
        for info in self._series:
            label = f"{info['name']}  ({info['size_z']} Z, {info['channels']} ch)"
            self.combo.addItem(label, info["value"])
        self.button.setVisible(len(self._series) > 1)
        self._emit_chosen()

    def set_used_images(self, used) -> None:
        """Grey the button out once every image of the file is a sample."""
        left = any(info["value"] not in used for info in self._series)
        self.button.setEnabled(left)
        self.button.setToolTip(
            "" if left else "Every image of this file is already a sample."
        )

    def select(self, value) -> None:
        """Select a saved ``image_series`` (name or index), keeping unknown ones."""
        text = str(value or "").strip()
        if not text:
            return
        index = self.combo.findData(text)
        if index < 0 and text.isdigit() and int(text) < len(self._series):
            index = int(text)
        if index < 0:
            # The path is no longer a .lif (already converted): keep the value.
            self.combo.addItem(text, text)
            index = self.combo.count() - 1
        self.combo.setCurrentIndex(index)
        self._emit_chosen()

    def _emit_chosen(self, *_args) -> None:
        index = self.combo.currentIndex()
        if 0 <= index < len(self._series):
            self._on_series_chosen(self._series[index])


def _checklist_dialog(parent, title: str, message: str, entries: list, required=None):
    """
    Tick-box list. ``entries`` is ``[(label, ticked, enabled), ...]``. With
    ``required``, OK is only allowed with exactly that many ticks. Returns the
    ticked positions, or None when cancelled.
    """
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    lay = QVBoxLayout(dialog)
    lay.addWidget(QLabel(message))
    items = QListWidget()
    for label, ticked, enabled in entries:
        item = QListWidgetItem(label)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if ticked else Qt.Unchecked)
        if not enabled:
            item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
        items.addItem(item)
    lay.addWidget(items)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    lay.addWidget(buttons)

    def _ticked() -> list:
        return [
            i for i, entry in enumerate(entries)
            if entry[2] and items.item(i).checkState() == Qt.Checked
        ]

    def _update_ok(*_args) -> None:
        if required is not None:
            buttons.button(QDialogButtonBox.Ok).setEnabled(len(_ticked()) == required)

    items.itemChanged.connect(_update_ok)
    _update_ok()
    dialog.resize(460, 280)
    if dialog.exec_() != QDialog.Accepted:
        return None
    return _ticked()


def pick_series_dialog(parent, series: list, used: dict):
    """Checklist of images; those in ``used`` are greyed out. None if cancelled."""
    entries = []
    for info in series:
        label = f"{info['name']}  ({info['size_z']} Z, {info['channels']} channels)"
        holder = used.get(info["value"])
        if holder:
            label += f"  - already {holder}"
        entries.append((label, not holder, not holder))
    picked = _checklist_dialog(
        parent, "Add series as samples",
        "One sample is created for each ticked image.", entries,
    )
    return None if picked is None else [series[i] for i in picked]


def pick_forms_to_delete(parent, labels: list, count: int):
    """Ask which ``count`` of the listed samples to delete. None if cancelled."""
    return _checklist_dialog(
        parent, "Delete samples", f"Tick exactly {count} sample(s) to delete.",
        [(label, False, True) for label in labels], required=count,
    )
