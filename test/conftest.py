"""Shared pytest fixtures for the BEHAV3D test-suite.

The napari plugin has a process-wide "something is running" guard
(``behav3d.napari._background_runner``): a non-silent ``BackgroundOperation`` is
refused while *any* other operation is still running. Tests build a fresh tab per
test but share the process, and a test that ends the moment its mock has been
called can leave that tab's worker thread still winding down -- which would make
the *next* test's first run get refused. Waiting for the app to go idle between
tests keeps each test independent, exactly as a real user pausing between clicks.
"""
import os
import time

import pytest

# Never let the "please wait" QMessageBox block a headless test run.
os.environ.setdefault("BEHAV3D_NO_BUSY_DIALOG", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Plots are written to files only (inherited by spawned worker processes too).
os.environ.setdefault("MPLBACKEND", "Agg")

# One OpenMP thread for the whole run (and every child process). An environment whose torch
# still comes from pip loads two OpenMP runtimes (conda's libomp for scikit-learn, and the copy
# bundled with the torch wheel); with more than one thread, scikit-learn then Cellpose
# segfaults, and torch then KMeans (HMM) segfaults or hangs, which would end the test run.
# The installer now puts torch from conda-forge on macOS/Linux (one runtime);
# test_e2e_pipeline.py::test_openmp_runtime_clash checks that in child processes with >1 thread.
_USER_OMP = os.environ.get("OMP_NUM_THREADS")   # restored for torch-only child processes
os.environ["OMP_NUM_THREADS"] = "1"

E2E_TIMEOUT_S = 1000      # a stage still running after this dumps every thread's traceback (repeats);
                          # longer than the Cellpose-SAM cancel (900 s) and the child-process timeouts
E2E_HARD_LIMIT_S = 2700   # ...and after this the run is ended (os._exit), so a deadlock can't stall it


def pytest_addoption(parser):
    group = parser.getgroup("behav3d end-to-end tests")
    group.addoption("--smoke", action="store_true",
                    help="e2e: only the fast smoke tier (marker e2e_smoke)")
    group.addoption("--quick", action="store_true",
                    help="e2e: everything except the heavy model backends (marker e2e_heavy)")
    group.addoption("--allow-skips", action="store_true",
                    help="e2e: let a backend whose weights/device are missing skip instead of fail")
    group.addoption("--update-manifest", action="store_true",
                    help="e2e: rewrite test/e2e_manifest.json (after reviewing the e2e test parts "
                         "the sync check named)")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: long-running benchmark; skipped unless BEHAV3D_RUN_SLOW=1",
    )
    config.addinivalue_line("markers", "e2e: end-to-end pipeline test (synthetic data, offline)")
    config.addinivalue_line("markers", "e2e_heavy: e2e case with a large model (left out by --quick/--smoke)")
    config.addinivalue_line("markers", "e2e_smoke: e2e case in the fast --smoke tier")
    config.addinivalue_line("markers", "e2e_order(n): run order among e2e tests (btrack and the app chain last)")
    # No test may reach the network: every non-loopback connection or DNS lookup is refused.
    import _e2e_infra

    _e2e_infra.install_offline_guard()
    _e2e_infra.install_log_collector()     # behav3d WARNING+ records fail an e2e stage
    _e2e_infra.USER_OMP["value"] = _USER_OMP
    _e2e_infra.ALLOW_SKIPS["value"] = bool(config.getoption("--allow-skips"))
    # Record executed behav3d code from collection on (module-level code included).
    _e2e_infra.EXECUTED.start(collecting=True)
    config._e2e_deselected = 0


def pytest_deselected(items):
    """Count deselected e2e tests (-k, --deselect, --lf, tiers): --update-manifest refuses then."""
    if items:
        config = items[0].config
        config._e2e_deselected = getattr(config, "_e2e_deselected", 0) + sum(
            1 for i in items if "e2e" in i.keywords)


def _e2e_order(item):
    if "e2e" not in item.keywords:
        return 0
    mark = item.get_closest_marker("e2e_order")
    return mark.args[0] if mark else 2


def pytest_collection_modifyitems(config, items):
    import _e2e_infra

    # Tiers deselect (never skip), so a quick run can't look like full coverage.
    smoke, quick = config.getoption("--smoke"), config.getoption("--quick")
    if smoke or quick:
        keep, drop = [], []
        for item in items:
            if "e2e" not in item.keywords:
                keep.append(item)
            elif smoke and "e2e_smoke" not in item.keywords:
                drop.append(item)
            elif "e2e_heavy" in item.keywords:
                drop.append(item)
            else:
                keep.append(item)
        if drop:
            config.hook.pytest_deselected(items=drop)
            _e2e_infra.DESELECTED.extend(i.nodeid for i in drop)
            items[:] = keep
    # --update-manifest refuses mixed runs: when other test files were collected, their imports
    # ran behav3d module-level code too, so the recorded set would depend on the invocation.
    # (Counted here, before pytest's own -m/-k deselection, on purpose: what was collected.)
    config._e2e_non_e2e_collected = sum(1 for i in items if "e2e" not in i.keywords)
    _e2e_infra.KNOWN_CASES.update(_e2e_infra.case_of(i.nodeid) for i in items if "e2e" in i.keywords)
    # A btrack C++ abort would end the process: run every other test before it (stable sort).
    items.sort(key=_e2e_order)
    if os.environ.get("BEHAV3D_RUN_SLOW") == "1":
        return
    skip_slow = pytest.mark.skip(reason="slow benchmark: set BEHAV3D_RUN_SLOW=1 to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "call":
        item._e2e_call_report = report
    return report


def _hard_stop(nodeid):
    import faulthandler
    import sys

    sys.stderr.write(f"\n[e2e] {nodeid} still running after {E2E_HARD_LIMIT_S} s: ending the run\n")
    faulthandler.dump_traceback(all_threads=True)
    os._exit(70)


@pytest.fixture(autouse=True)
def _e2e_environment(request, monkeypatch):
    """For e2e tests: child processes get proxy settings that lead to a recording loopback
    listener (they can't see the in-process guard), a hung stage dumps tracebacks and is ended
    after a hard limit, and executed behav3d files are recorded for the sync manifest."""
    if "e2e" not in request.keywords:
        yield
        return
    import faulthandler
    import threading

    import _e2e_infra

    for k, v in _e2e_infra.child_offline_env().items():
        monkeypatch.setenv(k, v)
    _e2e_infra.EXECUTED.begin(request.node.nodeid)
    faulthandler.dump_traceback_later(E2E_TIMEOUT_S, repeat=True, exit=False)
    watchdog = threading.Timer(E2E_HARD_LIMIT_S, _hard_stop, args=(request.node.nodeid,))
    watchdog.daemon = True
    watchdog.start()
    try:
        yield
    finally:
        watchdog.cancel()
        faulthandler.cancel_dump_traceback_later()
        rep = getattr(request.node, "_e2e_call_report", None)
        # the checks ran: passed, or xfailed (an xfail is reported as skipped + wasxfail)
        kept = rep is not None and (rep.passed or (rep.skipped and hasattr(rep, "wasxfail")))
        _e2e_infra.EXECUTED.end(kept)


def pytest_sessionfinish(session, exitstatus):
    import _e2e_infra

    ex = _e2e_infra.EXECUTED
    ex.stop()
    if not ex.tests:
        return
    config = session.config
    if not getattr(config, "_e2e_non_e2e_collected", 0):
        ex.merge_collection()
    problems = []
    if ex.error:
        problems.append(f"the sync recording did not run: {ex.error}")
    blocked = [b for b in _e2e_infra.BLOCKED if b[0] != "(outside e2e tests)"]
    if blocked:
        problems.append(f"{len(blocked)} network attempt(s) during e2e tests (blocked): "
                        + "; ".join(f"{t}: {a}" for t, a in blocked[:5]))
    if config.getoption("--update-manifest"):
        non_e2e = getattr(config, "_e2e_non_e2e_collected", 0)
        deselected = getattr(config, "_e2e_deselected", 0)
        if exitstatus != 0 or problems:
            problems.append("manifest NOT updated: the run had failures")
        elif non_e2e:
            problems.append(f"manifest NOT updated: {non_e2e} non-e2e tests were collected; run "
                            "test/run_tests.sh --update-manifest (it collects the e2e files only)")
        elif deselected:
            problems.append(f"manifest NOT updated: {deselected} e2e tests were deselected (a tier, "
                            "-k, --deselect or --lf); the update needs the full e2e tier")
        else:
            config._e2e_manifest_changes = _e2e_infra.update_manifest()
    else:
        unlisted = _e2e_infra.unlisted_executed()
        if unlisted:
            config._e2e_unlisted = unlisted
            problems.append(f"{len(unlisted)} file(s) ran in the e2e tests but are not in the manifest")
        # also when test_e2e_in_sync was deselected (-k): edited code this run executed
        problems.extend(f"the e2e tests may be out of date: {line}"
                        for line in _e2e_infra.changed_executed())
    if problems:
        config._e2e_session_problems = problems
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    import _e2e_infra

    tr = terminalreporter
    if _e2e_infra.DEVICES:
        tr.section("e2e devices (requested -> actual)")
        for backend, d in sorted(_e2e_infra.DEVICES.items()):
            tr.write_line(f"{backend:32s} {d['requested']:>10s} -> {d['actual']}")
    if _e2e_infra.EXECUTED.tests:
        tr.section("e2e not tested in this run")
        for what, why in _e2e_infra.NOT_TESTED.items():
            tr.write_line(f"- {what}: {why}")
        for line in _e2e_infra.device_paths_not_taken():
            tr.write_line(f"- {line}")
        for backend, why in _e2e_infra.UNAVAILABLE:
            tr.write_line(f"- {backend}: unavailable ({why})")
        if _e2e_infra.DESELECTED:
            tier = "--smoke" if config.getoption("--smoke") else "--quick"
            tr.write_line(f"- {len(_e2e_infra.DESELECTED)} e2e tests deselected by {tier}:")
            for nid in _e2e_infra.DESELECTED:
                tr.write_line(f"    {nid}")
    if _e2e_infra.BLOCKED:
        tr.section("e2e offline guard: blocked network attempts")
        for test, addr in _e2e_infra.BLOCKED:
            tr.write_line(f"  {test}: {addr}")
    result = getattr(config, "_e2e_manifest_changes", None)
    if result is not None:
        changes, not_refreshed = result
        tr.section("e2e manifest updated")
        for line in (changes or ["(no hash changes)"]) + not_refreshed:
            tr.write_line(line)
    unlisted = getattr(config, "_e2e_unlisted", None)
    if unlisted:
        tr.section("e2e sync check: files executed by the e2e tests but not in the manifest")
        for rel in unlisted:
            cases = sorted(_e2e_infra.EXECUTED.files.get(rel, ()))
            tr.write_line(f"  {rel} [{_e2e_infra.area_of(rel)}] run by: {', '.join(cases[:8])}")
        tr.write_line("Add checks for it in those cases, then run test/run_tests.sh --update-manifest.")
    problems = getattr(config, "_e2e_session_problems", None)
    if problems:
        tr.section("e2e session FAILED", red=True, bold=True)
        for line in problems:
            tr.write_line(f"FAILED (e2e session): {line}", red=True)


@pytest.fixture(autouse=True)
def _isolated_ui_settings(tmp_path, monkeypatch):
    """UI state (e.g. which segmentation panels are open) goes to a per-test file,
    never to the user's own settings."""
    monkeypatch.setenv("BEHAV3D_UI_SETTINGS_FILE", str(tmp_path / "ui_settings.ini"))


@pytest.fixture(autouse=True)
def _wait_for_background_work_to_settle():
    def _settle(timeout_s=10.0):
        try:
            from qtpy.QtWidgets import QApplication

            from behav3d.napari import _background_runner as br
        except Exception:
            return
        app = QApplication.instance()
        if app is None:
            return
        deadline = time.monotonic() + timeout_s
        while br.any_background_work(include_queue=False) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    _settle()
    yield
    _settle()
