"""How each Processing Queue step is started."""

from __future__ import annotations

from pathlib import Path

from behav3d.napari._queue_steps import QueueStep


def _live_preview(step: QueueStep) -> bool:
    """The "Show live preview" setting the step was added with (spec D7, R-21).

    Passed as ``live_preview=`` so the run never reads the page's box, which the
    user may have changed since; a step that has none runs without preview.
    """
    return bool((step.params or {}).get("live_preview", False))


def _all_invasiveness_targets(out_dir: Path, immune) -> list:
    """Every target present in the filtered data of the given immune types."""
    from behav3d.napari._analysis import _filtered_csv, _invasiveness_targets_in_csv

    found = [t for im in immune for t in _invasiveness_targets_in_csv(_filtered_csv(out_dir, im))]
    return sorted(set(found))


class QueueRunnersMixin:
    # ── Step runners (non-interactive) ─────────────────────────────────

    def _run_train(self, step: QueueStep, extra_callbacks):
        """Run classifier training (asynchronous; the queue advances when it finishes)."""
        parent = self.parent()
        while parent and not hasattr(parent, 'tabs'):
            parent = parent.parent()
        if parent and hasattr(parent, 'tabs'):
            parent.tabs.setCurrentIndex(2)  # Segmentation tab

        pc_widget = self.segmentation_tab.pixel_classifier_page
        # Training runs on the widget's BackgroundOperation; ``extra_callbacks``
        # fires only once it has really finished or failed, so the next step
        # (segmentation) cannot start while the classifier is still being written.
        pc_widget.run_train(interactive=False, extra_callbacks=extra_callbacks)
        return pc_widget  # lets the queue subscribe to the training progress

    def _run_segment(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run batch segmentation asynchronously.

        Performs a pre-flight check: if any saved .joblib classifier has a
        feature count that does not match what make_features will produce for
        this dataset's pixel size, the step is aborted immediately with a
        clear diagnostic instead of failing deep inside a worker thread.
        """
        pc = self.segmentation_tab.pixel_classifier_page
        conflict_msg = self._preflight_pixel_classifier_features(pc)
        if conflict_msg:
            # Reported in the queue's end summary, so no popup halts the run.
            from behav3d.napari._background_runner import fire_extra_callback
            fire_extra_callback(extra_callbacks, "on_failed", conflict_msg)
            return pc
        pc.run_batch_segmentation(
            interactive=False, skip_existing=skip_existing, block=False,
            extra_callbacks=extra_callbacks, plan=plan,
            run_params=step.params.get("run_params"), live_preview=_live_preview(step),
        )
        return pc

    def _preflight_pixel_classifier_features(self, pc_widget):
        """Return an error string if any .joblib classifier has a feature-count
        mismatch with the current make_features extractor, else return None."""
        try:
            import joblib
            import numpy as np
            from pathlib import Path
            from behav3d.preprocessing.segmentation.napari_pixelclassifier import make_features

            output_dir = self.metadata_loader.output_dir
            if not output_dir:
                return None
            pc_dir = Path(output_dir) / "images" / "PixelClassification"
            clf_files = list(pc_dir.glob("PixelClassifier_*.joblib")) if pc_dir.exists() else []
            if not clf_files:
                return None

            md = self.metadata_loader.metadata
            if md is None or md.empty:
                return None
            first_sample = md.iloc[0]
            pixel_xy = float(first_sample.get("pixel_distance_xy", 1.0))
            pixel_z  = float(first_sample.get("pixel_distance_z", pixel_xy))

            # Probe feature count: use a tiny dummy with the actual channel count.
            # We don't know how many channels were used at training time, so just
            # check the raw image channel count as an approximation.
            raw_shape = None
            try:
                from behav3d.io.images import load_image
                raw_path = Path(first_sample.get("raw_image_path", ""))
                zarr_path = Path(output_dir) / "images" / first_sample["sample_name"] / f"{first_sample['sample_name']}.zarr"
                probe_path = zarr_path if zarr_path.exists() else raw_path
                if probe_path.exists():
                    img = load_image(probe_path)
                    # shape: (T, C, Z, Y, X) or (T, C, Y, X)
                    n_ch = img.shape[1] if img.ndim >= 4 else 1
                    dummy = np.zeros((n_ch, 8, 8, 8), dtype=np.float32)
                    expected = make_features(pixel_xy, pixel_z, verbose=False)(dummy).shape[-1]
                    raw_shape = img.shape
            except Exception:
                return None  # can't probe → skip check

            if expected is None:
                return None

            mismatches = []
            for clf_path in clf_files:
                try:
                    clf = joblib.load(clf_path)
                    n_feat = getattr(clf, "n_features_in_", None)
                    if n_feat is not None and n_feat != expected:
                        mismatches.append((clf_path.name, int(n_feat), int(expected)))
                except Exception:
                    pass

            if not mismatches:
                return None

            lines = ["❌ Batch Segmentation aborted: classifier feature-count mismatch.\n"]
            for name, got, exp in mismatches:
                lines.append(
                    f"  • {name}: classifier expects {got} features "
                    f"but the current extractor produces {exp}."
                )
            lines.append(
                "\nThe classifier was likely trained with an older feature extractor.\n"
                "Please retrain it: go to the Pixel Classifier tab → "
                "\"Generate Training Data\" → \"Train Classifier\"."
            )
            return "\n".join(lines)
        except Exception:
            return None  # pre-flight errors must never block the user

    def _run_track(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run batch tracking asynchronously."""
        self.tracking_tab.run_batch_tracking(
            interactive=False, skip_existing=skip_existing, block=False,
            extra_callbacks=extra_callbacks, plan=plan,
            run_params=step.params.get("run_params"),
        )
        return self.tracking_tab

    def _run_feature_extract(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run batch feature extraction asynchronously."""
        if self.feature_extraction_tab is None:
            raise RuntimeError("Feature Extraction tab not wired to queue.")
        self.feature_extraction_tab.run_batch_feature_extraction(
            interactive=False, skip_existing=skip_existing, block=False,
            extra_callbacks=extra_callbacks, plan=plan,
            run_params=step.params.get("run_params"),
        )
        return self.feature_extraction_tab

    def _run_active_killing(self, step: QueueStep, extra_callbacks):
        """Run Active Killing with the frozen settings, in the background."""
        panel = getattr(self.feature_extraction_tab, "active_killing_panel", None)
        if panel is None:
            raise RuntimeError("Feature Extraction tab not wired to queue.")
        panel.run_analysis(
            interactive=False, extra_callbacks=extra_callbacks, params=step.params,
        )
        return panel

    def _run_cellpose_segment(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run cellpose segmentation asynchronously."""
        cp = self.segmentation_tab.cellpose_page
        cp.run_batch_cellpose(
            interactive=False, skip_existing=skip_existing, block=False,
            cell_type_override=step.params.get("cell_type"),
            model_path_override=step.params.get("model_path"),
            extra_callbacks=extra_callbacks, plan=plan,
            run_params=step.params.get("run_params"),
        )
        return cp

    def _run_cellpose_sam_segment(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run Cellpose-SAM segmentation from a queued params snapshot.

        ``step.params`` is the dict produced by
        :meth:`CellposeSAMWidget.get_queue_params`. As with APOC, the values are
        restored into the widget so the normal run path executes unchanged and
        the queue does not depend on whatever the user has since clicked.
        """
        cp = self.segmentation_tab.cellpose_sam_page
        p = step.params or {}

        model_name = p.get("model_name")
        if model_name and hasattr(cp, "combo_model"):
            idx = cp.combo_model.findText(str(model_name))
            if idx >= 0:
                cp.combo_model.setCurrentIndex(idx)

        # Torch device combo stores the device string as item data ("cuda:0"),
        # not as the display text ("GPU 0: NVIDIA ..."), so match on data.
        # The device combo is populated lazily (torch import), so probe before
        # matching -- otherwise ``findData`` misses against the seeded
        # single-item combo and the step silently runs on the wrong device.
        if hasattr(cp, "_ensure_torch_devices"):
            cp._ensure_torch_devices()
        device = p.get("device")
        if device and hasattr(cp, "combo_gpu_device"):
            idx = cp.combo_gpu_device.findData(str(device))
            if idx >= 0:
                cp.combo_gpu_device.setCurrentIndex(idx)

        if hasattr(cp, "btn_force_cpu"):
            cp.btn_force_cpu.setChecked(bool(p.get("force_cpu", False)))

        # Restored before the run so a queued step keeps the power profile it was
        # queued with; a queue is exactly where an unattended overnight run lives,
        # which is where an abrupt shutdown costs the most.
        if hasattr(cp, "spin_n_threads"):
            cp.spin_n_threads.setValue(int(p.get("n_threads") or 0))
        if hasattr(cp, "spin_cooldown"):
            cp.spin_cooldown.setValue(float(p.get("cooldown_s") or 0.0))

        all_cell_types = bool(p.get("all_cell_types", False))
        if hasattr(cp, "check_all_cell_types"):
            cp.check_all_cell_types.setChecked(all_cell_types)

        # With all_cell_types restored above, leaving the override unset lets the
        # page expand to every detected cell type at run time.
        cell_type = None if all_cell_types else p.get("cell_type")
        cp.run_batch_cellpose_sam(
            interactive=False, skip_existing=skip_existing, block=False,
            cell_type_override=cell_type,
            extra_callbacks=extra_callbacks, plan=plan, live_preview=_live_preview(step),
        )
        return cp

    def _run_dead_mask(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run Otsu dead mask segmentation asynchronously."""
        cp = self.segmentation_tab.cellpose_page
        cp.run_otsu_threshold(
            interactive=False, block=False, extra_callbacks=extra_callbacks,
            skip_existing=skip_existing, plan=plan,
            run_params=step.params.get("run_params"),
        )
        return cp

    def _run_filter(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run batch filtering asynchronously."""
        if self.filtering_tab is None:
            raise RuntimeError("Filtering tab not wired to queue.")
        self.filtering_tab.run_batch_filtering(
            interactive=False, skip_existing=skip_existing, block=False,
            extra_callbacks=extra_callbacks, plan=plan,
            run_params=step.params.get("run_params"),
        )
        return self.filtering_tab

    def _require_population_dynamics_tab(self):
        if self.analysis_tab is None or not hasattr(self.analysis_tab, "population_dynamics_tab"):
            raise RuntimeError("Analysis tab not wired to queue.")
        return self.analysis_tab.population_dynamics_tab

    def _run_async_analysis(self, dd, fn, desc, extra_callbacks):
        """Start an analysis-tab job on its worker thread.

        Wraps the ``population_dynamics_tab.run_*_for`` helpers so the state
        machine sees the same on_done / on_failed flow as the async batch
        methods.  ``fn`` runs off the GUI thread, so it must be a closure
        over values already snapshotted from widgets.  Returns ``dd`` so the
        queue can subscribe to its ``_bg.progress`` signal.
        """
        dd.run_in_background(fn, desc=desc, extra_callbacks=extra_callbacks)
        return dd

    def _run_death_dynamics(self, step: QueueStep, extra_callbacks):
        dd = self._require_population_dynamics_tab()
        cell_types = step.params.get("cell_types") or []
        group_cols = step.params.get("group_cols")  # frozen when the step was added
        return self._run_async_analysis(
            dd,
            lambda: dd.run_death_dynamics_for(
                cell_types, interactive=False, group_cols=group_cols,
            ),
            "Death Dynamics",
            extra_callbacks,
        )

    def _run_multi_org_death(self, step: QueueStep, extra_callbacks):
        dd = self._require_population_dynamics_tab()
        cell_types = step.params.get("cell_types") or []
        return self._run_async_analysis(
            dd,
            lambda: dd.run_multi_organoid_death_for(cell_types, interactive=False),
            "Combined Death Dynamics",
            extra_callbacks,
        )

    def _run_interaction(self, step: QueueStep, extra_callbacks):
        dd = self._require_population_dynamics_tab()
        cell_types = step.params.get("cell_types") or []
        interaction_cts = step.params.get("interaction_cell_types") or []
        group_by_line_condition = bool(
            step.params.get("group_by_line_condition", False)
        )
        return self._run_async_analysis(
            dd,
            lambda: dd.run_interaction_for(
                cell_types,
                interaction_cts,
                group_by_line_condition=group_by_line_condition,
                interactive=False,
            ),
            "Interaction Analysis",
            extra_callbacks,
        )

    def _run_multi_org_interaction(self, step: QueueStep, extra_callbacks):
        dd = self._require_population_dynamics_tab()
        cell_types = step.params.get("cell_types") or []
        interaction_cts = step.params.get("interaction_cell_types") or []
        time_window_min = float(step.params.get("time_window_min", 60.0))
        group_by = step.params.get("group_by", "organoid_type")
        annotate_line_condition = bool(
            step.params.get("annotate_line_condition", False)
        )
        analysis_period_t = step.params.get("analysis_period_t")
        if analysis_period_t is None:
            analysis_period_t = step.params.get("analysis_period_min")
        return self._run_async_analysis(
            dd,
            lambda: dd.run_multi_organoid_interaction_for(
                cell_types,
                interaction_cts,
                time_window_min=time_window_min,
                group_by=group_by,
                annotate_line_condition=annotate_line_condition,
                analysis_period_t=analysis_period_t,
                interactive=False,
            ),
            "Interaction Overview",
            extra_callbacks,
        )

    def _run_invasiveness(self, step: QueueStep, extra_callbacks):
        dd = self._require_population_dynamics_tab()
        # Prefer the multi-immune list; fall back to the legacy single field
        # for older queued steps.
        immune = step.params.get("immune_cell_types")
        if not immune:
            single = step.params.get("immune_cell_type")
            immune = [single] if single else []
        targets = step.params.get("targets") or []
        summary_stat = step.params.get("summary_stat", "mean")
        group_by_line_condition = bool(
            step.params.get("group_by_line_condition", False)
        )
        analysis_period_t = step.params.get("analysis_period_t")
        if analysis_period_t is None:
            analysis_period_t = step.params.get("analysis_period_min")
        out_dir = Path(self.metadata_loader.output_dir)
        return self._run_async_analysis(
            dd,
            lambda: dd.run_invasiveness_for(
                immune,
                targets or _all_invasiveness_targets(out_dir, immune),
                summary_stat=summary_stat,
                group_by_line_condition=group_by_line_condition,
                analysis_period_t=analysis_period_t,
                interactive=False,
            ),
            "Invasiveness Analysis",
            extra_callbacks,
        )

    def _run_apoc_segment(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run APOC GPU batch segmentation from a queued params snapshot.

        ``step.params`` is the dict produced by :meth:`APOCWidget.get_queue_params`.
        The values are restored into the widget so the existing
        ``_on_run_segmentation`` code path can run unchanged; only attributes
        that actually exist on :class:`APOCWidget` are touched.
        Dispatches asynchronously and returns the widget so the queue
        can subscribe to its progress signal.
        """
        apoc_widget = self.segmentation_tab.apoc_page
        p = step.params or {}
        tw = getattr(apoc_widget, "_training_widget", None)

        # GPU device
        gpu_name = p.get("gpu_device_name")
        if gpu_name and hasattr(apoc_widget, "combo_gpu_device"):
            idx = apoc_widget.combo_gpu_device.findText(str(gpu_name))
            if idx >= 0:
                apoc_widget.combo_gpu_device.setCurrentIndex(idx)

        force_cpu = p.get("force_cpu", False)
        if hasattr(apoc_widget, "btn_force_cpu"):
            # Without a GPU the CPU stays forced, whatever the step was saved with.
            no_gpu = not getattr(apoc_widget, "_apoc_gpu_devices", True)
            apoc_widget.btn_force_cpu.setChecked(bool(force_cpu) or no_gpu)

        # Classifier mode (one per cell type / one shared). Steps queued before
        # the mode existed have none and keep running whatever is set now.
        mode = p.get("apoc_classifier_mode")
        if mode in ("separate", "shared"):
            if tw is not None and hasattr(tw, "set_classifier_mode"):
                tw.set_classifier_mode(mode)
            else:
                params = getattr(getattr(apoc_widget, "metadata_loader", None), "behav3d_parameters", None)
                if isinstance(params, dict):
                    params.setdefault("apoc", {})["apoc_classifier_mode"] = mode

        # Strategy: snapshot stored ``strategy_name`` / ``strategy_index``.
        if tw is not None and tw.strategy_combo is not None:
            strat_name = p.get("strategy_name")
            if strat_name and tw.strategy_combo.findText(strat_name) >= 0:
                tw.strategy_combo.setCurrentText(strat_name)
            elif "strategy_index" in p:
                idx = int(p["strategy_index"])
                if 0 <= idx < tw.strategy_combo.count():
                    tw.strategy_combo.setCurrentIndex(idx)

        # Per-cell-type strategies in Advanced mode.
        per_ct_strategies = p.get("per_ct_strategies") or {}
        if tw is not None and per_ct_strategies:
            for ct, strat in per_ct_strategies.items():
                tab = tw.tabs.get(ct)
                if tab is None:
                    continue
                combo = getattr(tab, "_per_tab_strategy_combo", None)
                if combo is not None and combo.findText(str(strat)) >= 0:
                    combo.setCurrentText(str(strat))

        # Per-tab post-processing values.
        per_ct_params = p.get("per_ct_params") or {}
        if tw is not None and per_ct_params:
            for ct, cfg in per_ct_params.items():
                tab = tw.tabs.get(ct)
                if tab is None:
                    continue
                try:
                    tab.apply_config(cfg)
                except Exception:
                    pass

        # Worker / overwrite / timepoint settings.
        if "workers" in p and hasattr(apoc_widget, "spin_workers"):
            apoc_widget.spin_workers.setValue(int(p["workers"]))
        if hasattr(apoc_widget, "check_process_all"):
            if p.get("process_all", True):
                apoc_widget.check_process_all.setChecked(True)
            else:
                apoc_widget.check_process_all.setChecked(False)
                if hasattr(apoc_widget, "spin_t_start"):
                    apoc_widget.spin_t_start.setValue(int(p.get("t_start", 0)))
                if hasattr(apoc_widget, "spin_t_end"):
                    apoc_widget.spin_t_end.setValue(int(p.get("t_end", 100)))
        # Pass skip_existing per call rather than storing it on the widget,
        # so it does not carry over into later manual runs.
        apoc_widget._on_run_segmentation(
            interactive=False, block=False, extra_callbacks=extra_callbacks, plan=plan,
            overwrite_existing=not skip_existing, live_preview=_live_preview(step),
        )
        return apoc_widget

    def _run_convpaint_segment(self, step: QueueStep, skip_existing, extra_callbacks, plan=None):
        """Run ConvPaint batch segmentation from a queued params snapshot.

        ``step.params`` is the dict produced by :meth:`ConvPaintWidget.get_queue_params`.
        Mirrors :meth:`_run_apoc_segment`: values are restored into the widget so
        the existing ``_on_run_segmentation`` code path runs unchanged.
        Dispatches asynchronously and returns the widget for progress subscription.
        """
        convpaint_widget = self.segmentation_tab.convpaint_page
        p = step.params or {}
        tw = getattr(convpaint_widget, "_training_widget", None)

        # Torch device
        # The device combo is populated lazily (torch import), so probe before
        # matching -- otherwise ``findData`` misses against the seeded
        # single-item combo and the step silently runs on the wrong device.
        if hasattr(convpaint_widget, "_ensure_torch_devices"):
            convpaint_widget._ensure_torch_devices()
        device = p.get("device")
        if device and hasattr(convpaint_widget, "combo_gpu_device"):
            idx = convpaint_widget.combo_gpu_device.findData(str(device))
            if idx >= 0:
                convpaint_widget.combo_gpu_device.setCurrentIndex(idx)

        # Strategy
        if tw is not None and tw.strategy_combo is not None:
            strat_name = p.get("strategy_name")
            if strat_name and tw.strategy_combo.findText(strat_name) >= 0:
                tw.strategy_combo.setCurrentText(strat_name)
            elif "strategy_index" in p:
                idx = int(p["strategy_index"])
                if 0 <= idx < tw.strategy_combo.count():
                    tw.strategy_combo.setCurrentIndex(idx)

        # Per-cell-type strategies (Advanced mode)
        per_ct_strategies = p.get("per_ct_strategies") or {}
        if tw is not None and per_ct_strategies:
            for ct, strat in per_ct_strategies.items():
                tab = tw.tabs.get(ct)
                if tab is None:
                    continue
                combo = getattr(tab, "_per_tab_strategy_combo", None)
                if combo is not None and combo.findText(str(strat)) >= 0:
                    combo.setCurrentText(str(strat))

        # Per-tab post-processing values (apply via collect_params reverse path is
        # not available, so we apply individual widget values where present).
        per_ct_params = p.get("per_ct_params") or {}
        if tw is not None and per_ct_params:
            for ct, cfg in per_ct_params.items():
                tab = tw.tabs.get(ct)
                if tab is None or not isinstance(cfg, dict):
                    continue
                # ConvPaint per-tab keys are flat ``{ct}_<name>`` entries; the
                # tab itself exposes spinners/checkboxes named after the keys
                # it produced. Reverse-apply by looking for the corresponding
                # attribute on the tab.
                for key, value in cfg.items():
                    # Strip leading "{ct}_" prefix if present
                    short = key
                    prefix = f"{ct}_"
                    if short.startswith(prefix):
                        short = short[len(prefix):]
                    attr_map = {
                        "edt_threshold": "edt_threshold_spin",
                        "opening_nr_pixels": "opening_nr_pixels_spin",
                        "fill_holes": "fill_holes_cb",
                        "segment_size_min": "segment_size_min_spin",
                        "peak_min_distance": "peak_min_distance_spin",
                        "peak_min_ratio": "peak_min_ratio_spin",
                        "prob_mask_threshold": "prob_mask_threshold_spin",
                        "prob_seed_threshold": "prob_seed_threshold_spin",
                    }
                    attr_name = attr_map.get(short)
                    if attr_name is None:
                        continue
                    w = getattr(tab, attr_name, None)
                    if w is None:
                        continue
                    try:
                        if attr_name.endswith("_cb"):
                            w.setChecked(bool(value))
                        else:
                            w.setValue(float(value) if "threshold" in short or "ratio" in short or "distance" in short else int(value))
                    except Exception:
                        pass

        # Worker / overwrite / timepoint settings.
        if "workers" in p and hasattr(convpaint_widget, "spin_workers"):
            convpaint_widget.spin_workers.setValue(int(p["workers"]))
        if hasattr(convpaint_widget, "check_process_all"):
            if p.get("process_all", True):
                convpaint_widget.check_process_all.setChecked(True)
            else:
                convpaint_widget.check_process_all.setChecked(False)
                if hasattr(convpaint_widget, "spin_t_start"):
                    convpaint_widget.spin_t_start.setValue(int(p.get("t_start", 0)))
                if hasattr(convpaint_widget, "spin_t_end"):
                    convpaint_widget.spin_t_end.setValue(int(p.get("t_end", 100)))

        convpaint_widget._on_run_segmentation(
            interactive=False, block=False, extra_callbacks=extra_callbacks, plan=plan,
            overwrite_existing=not skip_existing, live_preview=_live_preview(step),
        )
        return convpaint_widget

    # ── Single Cell step runners ──────────────────────────────────────────

    def _require_single_cell_tab(self):
        """Return the SingleCellTab embedded in the AnalysisTab."""
        if self.analysis_tab is None:
            raise RuntimeError("Analysis tab not wired to queue.")
        sc = getattr(self.analysis_tab, "single_cell_tab", None)
        if sc is None:
            raise RuntimeError("Single Cell tab not found inside Analysis tab.")
        return sc

    def _run_sc_state_cluster(self, step: QueueStep, extra_callbacks):
        """Run HMM state clustering (asynchronous via BackgroundOperation)."""
        sc = self._require_single_cell_tab()
        ct = step.params.get("cell_type") or ""
        settings = step.params.get("settings")
        if settings is None and ct:
            # The settings could not be shown when the step was added, so they
            # are read from the tab now.
            idx = sc.cell_type_combo.findText(ct)
            if idx >= 0:
                sc.cell_type_combo.setCurrentIndex(idx)
        sc.state_tab.run_state_classification(
            interactive=False, extra_callbacks=extra_callbacks,
            cell_type=ct, settings=settings,
        )
        return sc.state_tab  # exposes ._bg.progress for queue progress bar

    def _run_sc_track_cluster(self, step: QueueStep, extra_callbacks):
        """Run track clustering with the method frozen at add time."""
        sc = self._require_single_cell_tab()
        sc.track_tab.run_track_clustering(
            interactive=False, extra_callbacks=extra_callbacks, job=step.params.get("job"),
        )
        return sc.track_tab

    def _run_sc_apply_hmm(self, step: QueueStep, extra_callbacks):
        sc = self._require_single_cell_tab()
        sc.state_tab.run_apply_hmm(step.params["job"], extra_callbacks)
        return sc.state_tab

    def _run_sc_train_track(self, step: QueueStep, extra_callbacks):
        sc = self._require_single_cell_tab()
        sc.track_tab.run_train_track(step.params["job"], extra_callbacks)
        return sc.track_tab

    def _run_sc_apply_track(self, step: QueueStep, extra_callbacks):
        sc = self._require_single_cell_tab()
        sc.track_tab.run_apply_track(step.params["job"], extra_callbacks)
        return sc.track_tab

    def _run_sc_report(self, step: QueueStep, extra_callbacks):
        sc = self._require_single_cell_tab()
        tab = sc.state_tab if step.params["report"].startswith("state_") else sc.track_tab
        tab.run_report_job(step.params["job"], extra_callbacks)
        return tab

    def _run_death_rerun(self, step: QueueStep, extra_callbacks):
        panel = self.feature_extraction_tab.panels.get(step.params.get("cell_type"))
        if panel is None:
            raise RuntimeError("That cell type is no longer in the Feature Extraction tab.")
        panel.run_death_rerun(step.params["job"], extra_callbacks)
        return panel

    def _run_killing_gifs(self, step: QueueStep, extra_callbacks):
        panel = getattr(self.feature_extraction_tab, "active_killing_panel", None)
        if panel is None:
            raise RuntimeError("Active Killing is not available in this project.")
        panel.run_gif_export(step.params["job"], extra_callbacks)
        return panel
