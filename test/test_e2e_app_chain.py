"""End-to-end through the real app: one ``BEHAV3DWidget`` runs every step from loading the
metadata to the analyses, the way a user does but without clicks. Each step's own run method
is called with its completion callbacks, and each must report done once and fail never.
The project is the main synthetic one (s1), Pixel Classifier models trained by the fixture.

It runs last (btrack, the immune default, is a C++ library that can abort the process).
Keep it in sync with the tabs: ``test_e2e_in_sync`` names this case ("test_app_chain") when a
UI file it runs changes.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import _e2e_infra as infra
import _e2e_synth as e
import _live_preview_synth as lps

pytestmark = [pytest.mark.e2e, pytest.mark.e2e_smoke, pytest.mark.e2e_order(4)]

STEP_TIMEOUT_S = 300
ND = lps.NDASH


def tab_logs_ok(widget, what):
    """Every tab's log (the read-only text boxes; they never print, so capfd can't see them) and
    the behav3d WARNING+ log records pass the problem check."""
    from qtpy.QtWidgets import QPlainTextEdit, QTextEdit

    boxes = [b for cls in (QPlainTextEdit, QTextEdit) for b in widget.findChildren(cls) if b.isReadOnly()]
    assert boxes, "no tab log boxes found"
    bad = [line for b in boxes for line in infra.bad_lines(b.toPlainText())]
    bad += infra.bad_log_lines(infra.LOG_WARNINGS.take())
    assert not bad, f"{what}: the tab logs report problems:\n  " + "\n  ".join(bad[:20])


def run_step(start, what, timeout=STEP_TIMEOUT_S):
    """Start a run with completion callbacks; it must finish with exactly one ``on_done``."""
    out = []
    cbs = {"on_done": lambda *a: out.append(("done", a)),
           "on_failed": lambda *a: out.append(("failed", a)),
           "on_stopped": lambda *a: out.append(("stopped", a))}
    t0 = time.time()
    start(cbs)
    lps.wait_until(lambda: out, timeout, what)
    lps.wait_idle(timeout)
    lps.pump(100)
    assert [k for k, _ in out] == ["done"], f"{what}: callbacks {out}"
    return t0, out[0][1]


def checked_step(widget, dp, root, start, what):
    """``run_step``, then the tab logs and the metadata on disk vs in memory."""
    t0, payload = run_step(start, what)
    tab_logs_ok(widget, what)
    disk_matches_memory(dp, root)
    return t0, payload


def newest_mtime(path):
    """Newest mtime anywhere under ``path`` (a zarr's own mtime does not change on chunk writes)."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_mtime
    return max((p.stat().st_mtime for p in path.rglob("*") if p.is_file()), default=0.0)


def assert_new(paths, since, what):
    for p in paths:
        assert Path(p).exists(), f"{what}: {p} was not written"
        assert newest_mtime(p) >= since - 1, f"{what}: {p} is older than the step"


def load_project(widget, root):
    dp = widget.data_prep_tab
    loaded = []
    dp.metadata_loaded.connect(lambda md: loaded.append(md))
    dp.csv_path_edit.setText(str(root / "metadata.csv"))
    dp.output_dir_edit.setText(str(root))
    assert dp._on_load_metadata() is True
    lps.wait_until(lambda: loaded or dp.metadata_info_label.text().startswith("\u274c"), 60, "metadata load")
    assert loaded, dp.metadata_info_label.text()
    lps.wait_idle()
    return dp


def disk_matches_memory(dp, root):
    disk = pd.read_csv(root / "metadata.csv")
    mem = dp.metadata
    for col in mem.columns:
        if col.endswith("_path"):
            assert col in disk.columns, f"metadata.csv lacks {col}"
            a = [str(v) for v in mem[col].fillna("")]
            b = [str(v) for v in disk[col].fillna("")]
            assert a == b, f"{col}: in memory {a} vs on disk {b}"


def make_widget(monkeypatch):
    import behav3d.napari._assistant as assistant
    from behav3d.napari import _queue_job as qj
    from napari.components import ViewerModel

    from behav3d.napari._widget import BEHAV3DWidget

    def no_assistant(*_a, **_k):
        raise RuntimeError("assistant dock disabled in this test")

    monkeypatch.setattr(assistant, "AssistantDock", no_assistant)
    monkeypatch.setattr(qj, "_queue_offer", None)
    return BEHAV3DWidget(ViewerModel())


def close_widget(widget):
    from qtpy.QtWidgets import QApplication

    lps.wait_idle()
    timer = getattr(widget.visualization_tab, "_display_save_timer", None)
    if timer is not None:
        timer.stop()
    widget.close()
    widget.deleteLater()
    QApplication.processEvents()
    lps.pump(50)


def test_app_chain(tmp_path, monkeypatch, capfd):
    lps.qapp()
    shown = lps.guard_modals(monkeypatch)
    lps.patch_side_effects(monkeypatch)
    root = tmp_path / "project"
    synth, _ = e.main_project(root, samples=("s1",))
    e.train_pixel_classifier(root, synth, ["tcell", "orga", "orgb", "dead"])
    T = synth.img.shape[0]

    widget = make_widget(monkeypatch)
    try:
        dp = load_project(widget, root)
        tab_logs_ok(widget, "metadata load")
        # the CSV was written before any step ran (no path columns): loading fills them in, and
        # the check asks for segmentation (and the dead mask) instead of failing
        import contextlib
        import io

        from behav3d.core.metadata import check_behav3d_metadata

        for ct in e.CELL_TYPES_MAIN:
            assert f"{'or' if ct.startswith('org') else 'im'}_{ct}_segments_image_path" in dp.metadata.columns
        assert "dead_mask_path" in dp.metadata.columns
        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            check_behav3d_metadata(dp.metadata.copy(), func=False)
        assert "Please run segmentation below." in report.getvalue(), report.getvalue()
        assert "No dead mask image" in report.getvalue(), report.getvalue()
        step = lambda start, what: checked_step(widget, dp, root, start, what)  # noqa: E731

        # 1. segmentation: Pixel Classifier, organoid parameters for r=6 spheres, preview at its default
        pc = widget.segmentation_tab.pixel_classifier_page
        assert set(pc.param_widgets) == set(e.CELL_TYPES_MAIN)
        for ct in e.ORGANOID_TYPES:
            w = pc.param_widgets[ct]
            ov = e.PC_ORGANOID_OVERRIDES
            w["unit_mgr"].set_native(w["edt"], ov["organoid_edt_thresholds"][ct])
            w["unit_mgr"].set_native(w["min_size"], ov["organoid_segment_size_mins"][ct])
            w["opening"].setValue(ov["organoid_opening_nr_pixels"][ct])
        pc.check_process_all.setChecked(True)
        pc.spin_workers.setValue(2)
        t0, _ = step(lambda cb: pc.run_batch_segmentation(interactive=False, block=False, extra_callbacks=cb),
                     "segmentation")
        from behav3d.io.images import load_image

        row = dp.metadata.iloc[0]
        for ct, n in (("tcell", 3), ("orga", 1), ("orgb", 1)):
            p = row[f"{'or' if ct.startswith('org') else 'im'}_{ct}_segments_image_path"]
            assert_new([p], t0, "segmentation")
            assert e.objects_per_frame(np.asarray(load_image(p))) == [n] * T, f"{ct} objects per frame"
        assert_new([row["dead_mask_path"]], t0, "segmentation")

        # 2. tracking with the panel defaults (btrack for T cells, organoids propagated together)
        tt = widget.tracking_tab
        assert list(tt.panels) == ["tcell"] and tt._all_organoids_panel is not None
        assert tt.panels["tcell"]._get_method_key() == "btrack", "the T-cell default tracker is not btrack"
        infra.rebind_btrack_log_stream()   # harness fix: btrack's logger may hold an earlier test's stream
        t0, _ = step(lambda cb: tt.run_batch_tracking(interactive=False, block=False, extra_callbacks=cb),
                     "tracking")
        row = dp.metadata.iloc[0]
        for ct, p, n in (("tcell", "im", 3), ("orga", "or", 1), ("orgb", "or", 1)):
            assert_new([row[f"{p}_{ct}_tracks_image_path"], row[f"{p}_{ct}_tracks_csv_path"]], t0, "tracking")
            df = pd.read_csv(row[f"{p}_{ct}_tracks_csv_path"])
            assert df["TrackID"].nunique() == n and len(df) == n * T, f"{ct}: {df.groupby('TrackID').size().to_dict()}"

        # 3. features: UI default list and threshold (10 % = 0.1), 2 workers (the spawn-pool path)
        fe = widget.feature_extraction_tab
        for ct, panel in fe.panels.items():
            assert {"movement", "intensity", "morphology", "contact", "death"} <= set(panel._selected_features()), ct
            if ct == "tcell":
                assert "invasiveness" in set(panel._selected_features()), "invasiveness not a UI default"
            assert panel.spin_dead_threshold.value() == 10.0
            panel.spin_workers.setValue(2)
        t0, _ = step(lambda cb: fe.run_batch_feature_extraction(interactive=False, block=False, extra_callbacks=cb),
                     "features")
        feats = {}
        for ct in e.CELL_TYPES_MAIN:
            path = root / "analysis" / ct / "track_features" / f"BEHAV3D_{ct}_combined_track_features.csv"
            assert_new([path], t0, "features")
            feats[ct] = pd.read_csv(path)
        tc = feats["tcell"]
        assert len(tc) == 3 * T
        speed = tc[tc["relative_time"] > 1].groupby("TrackID")["speed"].mean().sort_values()
        assert abs(speed.iloc[0] - e.speed_um_per_h(e.SLOW_STEP)) <= e.speed_um_per_h(0.3), speed
        assert (abs(speed.iloc[1:] - e.speed_um_per_h(e.FAST_STEP)) <= e.speed_um_per_h(0.3)).all(), speed
        assert tc.groupby("TrackID")["orga_contact"].any().sum() == 1, "exactly one T cell touches organoid A"
        dead = feats["orga"].sort_values("position_t")["dead"].astype(bool).tolist()
        assert dead == [t >= e.DEAD_ORG_START for t in range(T)], dead

        # 4. filtering
        ft = widget.filtering_tab
        for panel in ft.panels.values():     # the defaults (30 frames, 1000 voxels) suit real movies
            panel._time_unit_mgr.set_native(panel.spin_min_length, 3)
            panel._size_unit_mgr.set_native(panel.spin_min_size_t1, 10)
            # max length and "split long tracks" stay at the panel defaults (30 frames, on):
            # every track is shorter than the max, so all 3 must stay whole
        t0, _ = step(lambda cb: ft.run_batch_filtering(interactive=False, block=False, extra_callbacks=cb),
                     "filtering")
        filtered = root / "analysis" / "tcell" / "track_features" / "BEHAV3D_tcell_combined_track_features_filtered.csv"
        assert_new([filtered], t0, "filtering")
        fdf = pd.read_csv(filtered)
        assert fdf["TrackID"].nunique() == 3, f"{ft.panels['tcell'].collect_runtime_params()}"
        assert len(fdf) == 3 * T, "a whole track lost frames in filtering"

        # 5a. state classification on speed, 2 states (the tab's defaults assume longer movies)
        sc = widget.analysis_tab.single_cell_tab
        st = sc.state_tab
        sc.cell_type_combo.setCurrentText("tcell")
        sc._propagate_metadata_update()
        lps.wait_until(lambda: "speed" in st._timepoint_checkboxes, 60, "state feature checkboxes")
        for f, box in st._timepoint_checkboxes.items():
            box.setChecked(f == "speed")
        for box in (st.chk_net_disp, st.chk_straight, st.chk_msd):
            box.setChecked(False)
        st.combo_hmm_n_states_mode.setCurrentText("fixed")
        st.spin_hmm_n_states.setValue(2)
        st.spin_window_size.setValue(2)
        st.spin_hmm_feature_smoothing_window.setValue(1)
        t0, _ = step(lambda cb: st.run_state_classification(interactive=False, extra_callbacks=cb, cell_type="tcell"),
                     "state classification")
        assert_new([root / "analysis" / "tcell" / "behavioral_states" / "BEHAV3D_tcell_behavioral_states.h5ad"],
                   t0, "state classification")

        # 5b. population death dynamics (synchronous)
        t0 = time.time()
        assert widget.analysis_tab.population_dynamics_tab.run_death_dynamics_for(["orga"], interactive=False) is True
        assert_new([root / "analysis" / "orga" / "results" / "combined_general_orga_dynamics_analysis.csv"],
                   t0, "death dynamics")
        tab_logs_ok(widget, "death dynamics")

        # 5c. active killing, window 2 (the default 5 is longer than this movie), persisted as a click does
        ak = widget.feature_extraction_tab.active_killing_panel
        ak.spin_obs_window.setValue(2)
        ak._persist()
        t0, payload = step(lambda cb: ak.run_analysis(interactive=False, extra_callbacks=cb), "active killing")
        stats = payload[0][1]
        assert stats.get("total_active_killing_timepoints", 0) >= 1, stats
        # the killer is the T cell that touches organoid A (cell 1), and no other
        toucher = set(tc.loc[tc["orga_contact"].astype(bool), "TrackID"].astype(int))
        per_tp = sorted((root / "analysis" / "tcell" / "active_killing").glob("*/active_killing_per_timepoint_tcell.csv"))
        assert per_tp, "no active_killing_per_timepoint_tcell.csv written"
        killers = set()
        for f in per_tp:
            assert_new([f], t0, "active killing")
            k = pd.read_csv(f)
            killers |= set(k.loc[k["is_active_killing"].astype(bool), "immune_track_id"].astype(int))
        assert killers == toucher, f"killing by tracks {killers}, the organoid-A toucher is {toucher}"

        # 6. feature backprojection of speed
        bp = widget.analysis_tab.feature_backprojection_tab
        bp.combo_cell_type.setCurrentText("tcell")
        bp.combo_sample.setCurrentText("s1")
        lps.wait_until(lambda: bp.combo_feature.findText("speed") >= 0 and bp.btn_show.isEnabled(), 60, "feature list")
        bp.combo_feature.setCurrentText("speed")
        bp._on_show_clicked()
        lps.wait_until(lambda: "[Feature BP] speed" in lps.layer_names(widget.viewer), 60,
                       "feature backprojection layer: " + bp.status_label.text())
        assert "[Feature BP] tcell filtered TrackID" in lps.layer_names(widget.viewer)
        tab_logs_ok(widget, "feature backprojection")

        # 7. results panel lists the new outputs
        rp = widget.analysis_tab.results_panel
        lps.wait_until(lambda: not rp._scan_bg.is_running(), 30, "results scan idle")
        rp._last_scan_files = None
        rp.refresh()
        lps.wait_until(lambda: rp._last_scan_files is not None and not rp._scan_bg.is_running(), 60, "results scan")
        listed = {Path(f.path).name for f in rp._last_scan_files}
        for name in (filtered.name, "combined_general_orga_dynamics_analysis.pdf",
                     "active_killing_per_timepoint_tcell.csv"):
            assert name in listed, f"Results panel does not list {name}"
    finally:
        close_widget(widget)

    # 8. reload in a fresh app with fresh UI settings: panel parameters come back from
    # behav3d_parameters.yml, and the viewer shows every tracked type
    monkeypatch.setenv("BEHAV3D_UI_SETTINGS_FILE", str(tmp_path / "fresh_ui.ini"))
    w2 = make_widget(monkeypatch)
    try:
        load_project(w2, root)
        assert w2.feature_extraction_tab.active_killing_panel.spin_obs_window.value() == 2
        viz = w2.visualization_tab
        viz.sample_combo.setCurrentText("s1")
        viz._on_load_dataset()
        lps.pump(50)
        names = set(lps.layer_names(w2.viewer))
        for ct in e.CELL_TYPES_MAIN:
            for what in ("segments", "tracked segments", "tracks"):
                assert f"s1 {ND} {ct} {what}" in names, f"missing layer {ct} {what}: {sorted(names)}"
        assert f"s1 {ND} dead mask" in names
        bad = infra.bad_lines(viz.log.toPlainText())
        assert not bad, bad
    finally:
        close_widget(w2)
    teardown = infra.bad_log_lines(infra.LOG_WARNINGS.take())
    assert not teardown, f"warnings while closing the app: {teardown}"

    out, err = capfd.readouterr()
    text = out + "\n" + err
    bad = infra.bad_lines(text)
    first = text.find("Traceback (most recent call last)")
    detail = text[first:first + 3000] if first >= 0 else ""
    assert not bad, "the app logged problems:\n  " + "\n  ".join(bad[:30]) + "\n" + detail
    assert [m for m in shown if m[0] in ("warning", "critical")] == [], shown
