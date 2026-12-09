"""Opening a result PDF must not freeze the window while it is being rendered.

Page rendering runs on a worker thread; the napari layer is added back on the
GUI thread. Runs under pytest or standalone (behav3d conda env with qtpy).
"""
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np

_APP = None


def _app():
    global _APP
    from qtpy.QtWidgets import QApplication
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _pump(app, predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    return predicate()


def _make_pdf(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        for _ in range(2):
            fig, ax = plt.subplots(figsize=(2, 2))
            ax.plot([0, 1], [0, 1])
            pdf.savefig(fig)
            plt.close(fig)


def test_pdf_opens_without_blocking_and_shows_on_the_gui_thread():
    app = _app()
    from behav3d.napari import _pdf_view

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "result.pdf"
        _make_pdf(pdf_path)
        gate = threading.Event()
        render_thread = []
        shown = []

        def _slow_render(path, dpi=150, max_pages=None):
            render_thread.append(threading.current_thread())
            gate.wait(5)
            return np.zeros((2, 4, 4, 4), dtype=np.uint8)

        def _fake_show(path, stack, *, reuse=True):
            shown.append((path, stack.shape, threading.current_thread()))
            return "viewer"

        done = []
        with mock.patch.object(_pdf_view, "pdf_to_stack", _slow_render), mock.patch.object(
            _pdf_view, "show_pdf_stack", _fake_show
        ):
            started = time.monotonic()
            _pdf_view.open_pdf_in_napari_async(pdf_path, dpi=50, on_done=done.append)
            assert time.monotonic() - started < 1.0, "the call must return before rendering finishes"
            assert shown == []
            gate.set()
            assert _pump(app, lambda: bool(shown))
        assert render_thread[0] is not threading.main_thread()
        assert shown[0][0] == pdf_path and shown[0][1] == (2, 4, 4, 4)
        assert shown[0][2] is threading.main_thread()
        assert done == ["viewer"]


def test_pdf_render_error_is_reported_not_raised():
    app = _app()
    from behav3d.napari import _pdf_view

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "broken.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 not really")
        errors = []
        with mock.patch.object(_pdf_view, "pdf_to_stack", side_effect=RuntimeError("bad pdf")):
            _pdf_view.open_pdf_in_napari_async(pdf_path, on_error=errors.append)
            assert _pump(app, lambda: bool(errors))
        assert "bad pdf" in str(errors[0])


def test_pdf_that_does_not_exist_is_rejected_at_once():
    _app()
    from behav3d.napari import _pdf_view

    try:
        _pdf_view.open_pdf_in_napari_async(Path("missing.pdf"))
    except ValueError as exc:
        assert "Not a viewable PDF" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_open_pdf_in_napari_still_renders_and_shows_in_one_call():
    _app()
    from behav3d.napari import _pdf_view

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "result.pdf"
        _make_pdf(pdf_path)
        with mock.patch.object(_pdf_view, "show_pdf_stack", return_value="viewer") as show:
            assert _pdf_view.open_pdf_in_napari(pdf_path, dpi=40) == "viewer"
        stack = show.call_args.args[1]
        assert stack.ndim == 4 and stack.shape[0] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
