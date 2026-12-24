"""Stop vs. the "Something is still running … Add to queue" offer (fix F4).

The app (``_widget.py::_offer_queue_on_run_buttons``) installs the queue offer
(``_queue_job.offer_queue``) as an event filter on the segmentation Run buttons.
While work runs, that filter eats a press on the button and asks to queue the
step instead. During a page's own run the Run button reads
"⏹  Stop after this timepoint": a press on it must stop the run, not open the
queue offer. Other Run buttons that are disabled during the run keep the offer.

The pages are built here without ``_widget.py`` (as the acceptance checks do),
so the test installs the real filter itself, sets a stub queue handler, starts
the page's stub run and presses the button with a real mouse click
(``QTest.mouseClick``), so the event filter sees the press.

Synthetic data only (``_live_preview_synth``); no real images.
"""
import pytest

import _live_preview_synth as syn

SAM_CTS = (("tcell", "im"), ("tumor", "ot"))
CART = {"apoc": "btn_queue_apoc_segment", "convpaint": "btn_queue_segment",
        "pixel_classifier": "btn_queue_segment", "cellpose_sam": "btn_queue_cellpose_sam"}


def _wire_queue_offer(monkeypatch, run_buttons, cart):
    """The app's queue offer on ``run_buttons`` with a stub handler; records every ask."""
    from behav3d.napari import _queue_job as qj

    asked, queued = [], []

    def fake_ask(parent):
        asked.append(parent)
        return False  # "Cancel": nothing is queued

    monkeypatch.setattr(qj, "_ask_add_to_queue", fake_ask)
    monkeypatch.setattr(qj, "_queue_offer", None)
    qj.set_queue_offer(lambda add: queued.append(add))
    for button in run_buttons:
        qj.offer_queue(button, cart)
    return asked, queued


def _click(button):
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest

    QTest.mouseClick(button, Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))
    syn.pump(50)


def _start(tmp_path, monkeypatch, key):
    point = ("s1", "tcell" if key == "cellpose_sam" else None, 1)
    gates = syn.Gates(point)
    env = syn.page_env(tmp_path / key, monkeypatch, key, per_t_hook=gates,
                       cell_types=SAM_CTS if key == "cellpose_sam" else syn.CELL_TYPES)
    env.tab.resize(640, 900)
    env.tab.show()
    env.page.apply_panel.set_open(True, remember=False)  # every row shown, not only the main one
    syn.pump(50)
    return env, gates, point


@pytest.mark.parametrize("key", syn.PAGES)
def test_mouse_press_on_stop_stops_instead_of_offering_the_queue(tmp_path, monkeypatch, key):
    from behav3d.napari import _background_runner as br
    from behav3d.napari import _run_controls as rc

    env, gates, point = _start(tmp_path, monkeypatch, key)
    page = env.page
    btn = syn.run_button(page, key)
    asked, queued = _wire_queue_offer(monkeypatch, [btn], getattr(page, CART[key]))
    try:
        syn.run_page(page, key)
        gates.wait_reached(*point)
        syn.pump(50)
        assert br.any_background_work(), "the run counts as background work"
        assert btn.text() == rc.STOP_TEXT and btn.isEnabled()
        assert btn.isVisible(), f"{key}: Stop button visible for a real click"
        session = page.live_session
        assert session is not None

        _click(btn)

        assert asked == [], f"{key}: the queue offer opened instead of stopping"
        assert queued == []
        assert session.stop.is_set(), f"{key}: stop request set"
        assert btn.text() == rc.STOPPING_TEXT, f"{key}: button reads {btn.text()!r}"
        assert not btn.isEnabled()

        _click(btn)  # a press on the disabled "Stopping…" button: still no offer
        assert asked == [], f"{key}: the queue offer opened on Stopping"
    finally:
        gates.release()
        syn.wait_idle()
    assert not rc.is_stop_button(btn), f"{key}: stop mode cleared after the run"
    assert btn.text() != rc.STOP_TEXT


@pytest.mark.parametrize("key, other_name",
                         (("apoc", "_global_run_instance_btn"), ("cellpose_sam", "btn_preview")))
def test_disabled_other_run_button_still_offers_the_queue(tmp_path, monkeypatch, key, other_name):
    """D8/R-17: the page's other Run buttons are disabled during a run and keep the queue offer."""
    from behav3d.napari import _run_controls as rc

    env, gates, point = _start(tmp_path, monkeypatch, key)
    page = env.page
    other = getattr(page, other_name)
    other.setVisible(True)
    other.setEnabled(True)
    btn = syn.run_button(page, key)
    asked, _queued = _wire_queue_offer(monkeypatch, [btn, other], getattr(page, CART[key]))
    try:
        syn.run_page(page, key)
        gates.wait_reached(*point)
        syn.pump(50)
        assert not other.isEnabled() and other.toolTip() == rc.BUSY_TIP
        assert not rc.is_stop_button(other)
        _click(other)
        assert len(asked) == 1, f"{key}: {other_name} offers the queue during the run"
        assert not page.live_session.stop.is_set(), "the offer does not stop the run"
        assert btn.text() == rc.STOP_TEXT
    finally:
        gates.release()
        syn.wait_idle()


def test_apoc_cell_type_run_stops_from_its_button_and_batch_button_offers(tmp_path, monkeypatch):
    """APOC "Run <CellType> Segmentation" becomes Stop for a cell-type-only run; the batch
    button is then the disabled one and keeps the offer."""
    from behav3d.napari import _run_controls as rc

    env, gates, point = _start(tmp_path, monkeypatch, "apoc")
    page = env.page
    ct_btn = page._global_run_instance_btn
    ct_btn.setVisible(True)
    ct_btn.setEnabled(True)
    batch = page.btn_run_segmentation
    asked, _queued = _wire_queue_offer(monkeypatch, [batch, ct_btn], page.btn_queue_apoc_segment)
    try:
        page._on_run_segmentation(interactive=True, block=False, only_cell_types=["tcell"])
        syn.wait_until(lambda: page.live_session is not None and ct_btn.text() == rc.STOP_TEXT,
                       20, "cell-type button reads Stop")
        syn.pump(50)
        assert ct_btn.isVisible() and ct_btn.isEnabled()
        assert not batch.isEnabled()

        _click(batch)
        assert len(asked) == 1, "the disabled batch button offers the queue"
        assert not page.live_session.stop.is_set()

        session = page.live_session
        _click(ct_btn)
        assert len(asked) == 1, "Stop did not open the queue offer"
        assert session.stop.is_set()
        assert ct_btn.text() == rc.STOPPING_TEXT
    finally:
        gates.release()
        syn.wait_idle()


def test_full_widget_stop_buttons_get_the_press(monkeypatch):
    """Through the app itself (``BEHAV3DWidget``, which installs the queue offer on the Run
    buttons): on every page a press on Stop reaches ``RunControls`` while work runs.

    Built on a canvas-free ``ViewerModel`` with the side effects off: no assistant dock
    (it would read the user's assistant settings), no APOC GPU selection, a 'ready'
    Cellpose-SAM env without a probe, every dialog recorded instead of shown. The run
    itself is not started here (the tests above do that per page): the page's
    ``run_controls.set_running()`` is what a run's session calls, and a real busy scope
    makes ``any_background_work()`` true.
    """
    from qtpy.QtWidgets import QApplication

    syn.qapp()
    shown = syn.guard_modals(monkeypatch)
    syn.patch_side_effects(monkeypatch)
    import behav3d.napari._assistant as assistant
    from behav3d.napari import _background_runner as br
    from behav3d.napari import _queue_job as qj
    from behav3d.napari import _run_controls as rc

    def no_assistant(*_a, **_k):
        raise RuntimeError("assistant dock disabled in this test")

    monkeypatch.setattr(assistant, "AssistantDock", no_assistant)
    monkeypatch.setattr(qj, "_queue_offer", None)  # restored after the test
    asked = []
    monkeypatch.setattr(qj, "_ask_add_to_queue", lambda parent: asked.append(parent) or False)

    from napari.components import ViewerModel
    from behav3d.napari._widget import BEHAV3DWidget

    widget = BEHAV3DWidget(ViewerModel())
    try:
        assert qj._queue_offer is not None, "the app set its queue offer handler"
        seg = widget.segmentation_tab
        widget.tabs.blockSignals(True)
        widget.tabs.setCurrentWidget(seg)
        widget.tabs.blockSignals(False)
        # No project is loaded: show the method pages instead of the "load metadata" note.
        seg.stack.setCurrentWidget(seg.main_content)
        widget.resize(640, 900)
        widget.show()
        for key in syn.PAGES:
            page = syn.page_of(seg, key)
            btn = syn.run_button(page, key)
            assert btn.findChildren(qj._QueueOffer), f"{key}: the app put the queue offer on Run"
            seg.method_combo.setCurrentIndex(syn.METHOD_INDEX[key])
            page.apply_panel.set_open(True, remember=False)
            syn.pump(50)
            stops = []
            page.run_controls.stop_requested.connect(lambda: stops.append(1))
            with br.busy_scope("test: a run in progress"):
                page.run_controls.set_running(btn, follow=False)
                syn.pump(20)
                assert br.any_background_work()
                assert btn.isVisible() and btn.text() == rc.STOP_TEXT
                _click(btn)
                assert asked == [], f"{key}: the queue offer opened instead of stopping"
                assert stops == [1], f"{key}: stop requested"
                assert btn.text() == rc.STOPPING_TEXT
                page.run_controls.set_idle()
                syn.pump(20)
                assert not rc.is_stop_button(btn)
                cart = getattr(page, CART[key])  # without a project it may be off: it can queue here
                cart.setVisible(True)
                cart.setEnabled(True)
                btn.setEnabled(False)  # a disabled Run button while work runs: the offer is back
                _click(btn)
                assert len(asked) == 1, f"{key}: the offer still works on a disabled Run button"
                asked.clear()
                btn.setEnabled(True)
        assert [s for s in shown if s[0] != "exec"] == [], shown
    finally:
        widget.close()
        widget.deleteLater()
        QApplication.processEvents()
