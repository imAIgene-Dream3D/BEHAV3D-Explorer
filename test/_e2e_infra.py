"""Infrastructure for the end-to-end pipeline tests: offline guard, device records, the stage
``Chain``, the output-marker check, the coverage registry and the code/test sync manifest.

Nothing here talks to the network; the guard makes sure nothing else in the test process does
either (loopback and Unix sockets stay allowed, so local stubs and multiprocessing keep working).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import socket
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "behav3d"
MANIFEST = Path(__file__).with_name("e2e_manifest.json")

# ─────────────────────────────────────────────────────────────────────────────
# offline guard (installed from conftest.pytest_configure, for every run)
# ─────────────────────────────────────────────────────────────────────────────
_LOOPBACK = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "ip6-localhost"}
_ORIG = {}
BLOCKED = []          # (test, address) of every blocked attempt; any one fails an e2e session


def _is_local(host):
    if host is None:
        return True
    h = host.decode() if isinstance(host, bytes) else str(host)
    return h in _LOOPBACK or h.startswith("127.") or h == ""


def _blocked(what):
    BLOCKED.append((EXECUTED.current or "(outside e2e tests)", str(what)))


def install_offline_guard():
    """Refuse every non-loopback connection and DNS lookup in this process.

    Limits: ``sendto`` without ``connect`` (plain UDP) and resolvers inside C extensions are not
    patched; child processes are covered by the proxy variables from ``child_offline_env()``."""
    if _ORIG:
        return
    _ORIG["connect"] = socket.socket.connect
    _ORIG["connect_ex"] = socket.socket.connect_ex
    _ORIG["getaddrinfo"] = socket.getaddrinfo
    _ORIG["create_connection"] = socket.create_connection

    def _check(sock, address):
        if getattr(sock, "family", None) == getattr(socket, "AF_UNIX", object()):
            return
        host = address[0] if isinstance(address, tuple) and address else address
        if not _is_local(host):
            _blocked(address)
            raise ConnectionRefusedError(f"e2e offline guard: connection to {address!r} blocked")

    def connect(self, address):
        _check(self, address)
        return _ORIG["connect"](self, address)

    def connect_ex(self, address):
        _check(self, address)
        return _ORIG["connect_ex"](self, address)

    def getaddrinfo(host, *a, **k):
        if not _is_local(host):
            _blocked(f"dns:{host}")
            raise socket.gaierror(socket.EAI_NONAME, f"e2e offline guard: lookup of {host!r} blocked")
        return _ORIG["getaddrinfo"](host, *a, **k)

    def create_connection(address, *a, **k):
        if not _is_local(address[0]):
            _blocked(address)
            raise ConnectionRefusedError(f"e2e offline guard: connection to {address!r} blocked")
        return _ORIG["create_connection"](address, *a, **k)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    socket.create_connection = create_connection


_PROXY = {}


def _proxy_port():
    """A loopback listener that stands in for an HTTP(S) proxy. Child processes (spawn pools, the
    Cellpose-SAM worker) can't see the in-process guard, so their proxy variables point here:
    every connection is recorded as a blocked network attempt and closed without a reply."""
    if "port" not in _PROXY:
        import threading

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))                # loopback only, ephemeral port
        srv.listen(16)

        def serve():
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    return
                with conn:
                    conn.settimeout(2)
                    try:
                        first = conn.recv(256).split(b"\r\n", 1)[0].decode("latin-1")
                    except OSError:
                        first = "?"
                _blocked(f"proxy request from a child process or library: {first[:120]}")

        threading.Thread(target=serve, name="e2e-offline-proxy", daemon=True).start()
        _PROXY["port"] = srv.getsockname()[1]
    return _PROXY["port"]


def child_offline_env():
    """Set on every e2e test (monkeypatch undoes them afterwards) so child processes cannot reach
    the network either; their attempts land on ``_proxy_port()`` and fail the session."""
    url = f"http://127.0.0.1:{_proxy_port()}"
    return {"HTTP_PROXY": url, "HTTPS_PROXY": url, "http_proxy": url, "https_proxy": url,
            "ALL_PROXY": url, "all_proxy": url,
            "NO_PROXY": "127.0.0.1,localhost,::1", "no_proxy": "127.0.0.1,localhost,::1",
            "HF_HUB_OFFLINE": "1"}

# ─────────────────────────────────────────────────────────────────────────────
# devices
# ─────────────────────────────────────────────────────────────────────────────
DEVICES = {}          # backend -> {"requested": ..., "actual": ...}


USER_OMP = {"value": None}    # OMP_NUM_THREADS before conftest set it to 1


def env_as_in_app(env):
    """For child processes that load only torch (the Cellpose-SAM sidecar): undo the test run's
    OMP_NUM_THREADS=1 (it would make the worker single-threaded and many times slower)."""
    if USER_OMP["value"] is None:
        env.pop("OMP_NUM_THREADS", None)
    else:
        env["OMP_NUM_THREADS"] = USER_OMP["value"]
    return env


def forced_cpu():
    return os.environ.get("BEHAV3D_E2E_DEVICE", "").lower() == "cpu"


def torch_device():
    """Best torch device: CUDA, then Apple MPS, then CPU (or CPU when forced)."""
    if forced_cpu():
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def opencl_device_name():
    """Name of the OpenCL device APOC should use: a GPU first, then PoCL/CPU (``None`` = none)."""
    try:
        import pyopencl as cl
    except Exception:
        return None
    gpus, cpus = [], []
    for plat in cl.get_platforms():
        for dev in plat.get_devices():
            (gpus if dev.type & cl.device_type.GPU else cpus).append(dev.name)
    if forced_cpu():
        return cpus[0] if cpus else None
    return (gpus or cpus or [None])[0]


def record_device(backend, requested, actual):
    DEVICES[backend] = {"requested": str(requested), "actual": str(actual)}


# ─────────────────────────────────────────────────────────────────────────────
# availability skips (strict unless --allow-skips)
# ─────────────────────────────────────────────────────────────────────────────
ALLOW_SKIPS = {"value": False}
UNAVAILABLE = []      # (backend, why)


def e2e_unavailable(backend, why):
    """The one way an e2e test may skip for a missing dependency: a failure unless
    ``--allow-skips`` is given, so a backend can never silently drop out of the run."""
    UNAVAILABLE.append((backend, why))
    if ALLOW_SKIPS["value"]:
        pytest.skip(f"{backend} unavailable: {why}")
    pytest.fail(f"{backend} unavailable: {why} (pass --allow-skips to skip it instead)")


# ─────────────────────────────────────────────────────────────────────────────
# output markers: stages that log a problem instead of raising
# ─────────────────────────────────────────────────────────────────────────────
DENY = [
    r"Error processing", r"Traceback \(most recent call last\)", "\u274c",
    "\u26a0\ufe0f Could not", r"Dead channel data not found", r"nothing to do",
    r"(?i)\bskipping\b", r"(?i)\bfailed\b",
]
ALLOW = [
    r"Skipping conversion to zarr, as file already exists",
    r"Skipping death classifier \(no dead channel\)",
    r"- Skipping \S+ (segments|tracks): Path not defined",   # viewer: type not run in this case
    r"Skipping \w[\w ]* calculations as not requested in features_choice",
]


class _LogWarnings(logging.Handler):
    """WARNING+ records of the ``behav3d.*`` loggers. pytest's logging plugin keeps them away from
    stderr, so capfd alone would miss e.g. a swallowed live-run listener error."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - a bad format string is still a warning to show
            msg = str(record.msg)
        self.lines.append(f"[log {record.levelname} {record.name}] {msg}".splitlines()[0])

    def take(self):
        out, self.lines = self.lines, []
        return out


LOG_WARNINGS = _LogWarnings()


def install_log_collector():
    lg = logging.getLogger("behav3d")
    if LOG_WARNINGS not in lg.handlers:
        lg.addHandler(LOG_WARNINGS)


def bad_log_lines(lines, extra_allow=()):
    """Every collected behav3d WARNING+ record that matches no allow pattern."""
    allow = [re.compile(p) for p in list(ALLOW) + list(extra_allow)]
    return [l for l in lines if not any(a.search(l) for a in allow)]


def bad_lines(text, extra_allow=()):
    """Lines of ``text`` that match a deny marker and no allow pattern."""
    allow = [re.compile(p) for p in list(ALLOW) + list(extra_allow)]
    deny = [re.compile(p) for p in DENY]
    out = []
    for line in text.splitlines():
        if any(d.search(line) for d in deny) and not any(a.search(line) for a in allow):
            out.append(line.strip())
    return out


def rebind_btrack_log_stream():
    """Test-harness fix, not an app change: btrack's logger keeps the stderr object that was
    current when btrack was first imported. Under pytest that is the previous test's capture
    stream, closed by now, so every log call prints a "--- Logging error ---" traceback. Point
    the handlers at the current stderr; in the app stderr never closes."""
    for h in logging.getLogger("btrack").handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            h.stream = sys.stderr      # not setStream(): that flushes the closed stream first


# ─────────────────────────────────────────────────────────────────────────────
# Chain: lazily run a case's stages in order, report each failure once
# ─────────────────────────────────────────────────────────────────────────────
class StageFailed(AssertionError):
    pass


class Chain:
    """One case: an ordered list of ``(stage, fn)``. ``fn(ctx)`` does the work and its checks.

    ``result(stage)`` runs any missing upstream stages first (so ``-k`` and any test order give
    the same outcome). When a stage fails, the first test that meets the failure reports it;
    every later stage of the case skips with the reason. ``snapshots`` lists stages after which
    the case folder is frozen (read-only) so forks start from exactly that state.
    """

    def __init__(self, case, make_ctx, stages, snapshots=(), allow=()):
        self.case = case
        self.make_ctx = make_ctx
        self.stages = list(stages)
        self.snapshot_after = set(snapshots)
        self.snapshots = {}
        self.allow = tuple(allow)
        self.ctx = None
        self.done = {}
        self.error = None
        self.error_stage = None
        self.reported = False

    def names(self):
        return [n for n, _ in self.stages]

    def _fail_or_skip(self):
        if not self.reported:
            self.reported = True
            raise StageFailed(f"{self.case}::{self.error_stage} failed: {self.error!r}") from self.error
        if isinstance(self.error, pytest.xfail.Exception):
            pytest.xfail(f"{self.case}: upstream {self.error_stage}: {self.error}")
        pytest.skip(f"{self.case}: upstream {self.error_stage} failed: {self.error!r}")

    def result(self, stage, capfd=None):
        if stage not in self.names():
            raise KeyError(f"{self.case} has no stage {stage!r}")
        if stage in self.done:
            # finished before a later stage failed: forks of it and the stage itself stay valid,
            # so the outcome doesn't depend on the order or on -k
            return self.done[stage]
        if self.error is not None:
            self._fail_or_skip()
        setup_logs = self.ctx is None
        if self.ctx is None:
            LOG_WARNINGS.take()          # what setup logs is checked with the first stage below
            try:
                self.ctx = self.make_ctx()
            except KeyboardInterrupt:
                raise
            except BaseException as exc:  # noqa: BLE001 - recorded; reported by the first test only
                self.error, self.error_stage = exc, "setup"
                if isinstance(exc, (pytest.skip.Exception, pytest.fail.Exception)):
                    self.reported = True       # e.g. e2e_unavailable: this test shows it as is,
                    raise                      # later stages skip with the reason
                self._fail_or_skip()
        for name, fn in self.stages:
            if name in self.done:
                if name == stage:
                    break
                continue
            try:
                if not setup_logs:
                    LOG_WARNINGS.take()
                setup_logs = False
                value = fn(self.ctx)
                allow = self.allow + tuple(getattr(self.ctx, "allow", ()))
                bad = bad_log_lines(LOG_WARNINGS.take(), allow)
                if capfd is not None:
                    out, err = capfd.readouterr()
                    sys.stdout.write(out)
                    sys.stderr.write(err)
                    bad += bad_lines(out + "\n" + err, allow)
                if bad:
                    raise StageFailed(f"{name} logged problems:\n  " + "\n  ".join(bad[:20]))
                if name in self.snapshot_after:
                    self.snapshots[name] = self.ctx.freeze(name)
                # done only once its log checks and snapshot passed: forks and the early
                # return above never see a stage that failed late
                self.done[name] = value
            except KeyboardInterrupt:
                raise
            except BaseException as exc:  # noqa: BLE001
                self.error, self.error_stage = exc, name
                if isinstance(exc, (pytest.skip.Exception, pytest.fail.Exception)):
                    self.reported = True
                    raise
                self._fail_or_skip()
            if name == stage:
                break
        return self.done[stage]


# ─────────────────────────────────────────────────────────────────────────────
# coverage registry: every method the app offers has a case or a "not tested" reason
# ─────────────────────────────────────────────────────────────────────────────
NOT_TESTED = {
    "convpaint fe vgg (UI default)": "weights not cached; the test never downloads",
    "convpaint fe vgg-m": "weights not cached",
    "convpaint fe vgg-l": "weights not cached",
    "convpaint fe dino-jafar": "weights not cached",
    "convpaint fe cellpose": "not available offline in this env",
    "convpaint fe ilastik": "not installed",
    "training through the app widgets": "interactive; fixtures write the same model files",
    "cellpose v3 training": "interactive and slow",
    "apoc shared x non-default strategies": "the separate-mode cases cover each strategy",
    "cellpose-sam options (remove flat, norm3D, size filter, one batch)": "defaults only",
    "processing queue engine end to end": "follow-up",
    "interactive segment editor UI": "the editing functions underneath are tested",
    "rebuild merged (multicolor)": "covered by test_rebuild_merged_edits.py",
    "State Trajectory tab (bouts basis, leiden clustering, train/apply track model)":
        "follow-up (DTW/UMAP need more cells and numba warm-up)",
    "interaction and invasiveness analyses": "follow-up (need more cells)",
    "combined (multi-organoid) death and interaction analyses": "follow-up",
    "single-cell reports (composition, transitions, heatmaps, comparisons, contact/killing)": "follow-up "
        "(plot-only outputs; plot image regression is out of scope)",
    "death rerun (re-threshold the dead mask on existing features)": "follow-up",
    "killing GIF export": "follow-up (plot-only output)",
    "external-tool steps": "run tools outside BEHAV3D",
    "scikit-learn and torch in one process with >1 OpenMP thread, in-process": "the e2e run uses "
        "OMP_NUM_THREADS=1 in-process; the child processes of test_openmp_runtime_clash cover >1 thread",
}


def device_paths_not_taken():
    """Device paths this run did not take, from what the backends actually used."""
    out = []
    apoc = DEVICES.get("apoc")
    if apoc and not any(k in apoc["actual"].lower() for k in ("pthread", "cpu", "pocl")):
        out.append("APOC on PoCL/CPU: not taken (GPU used); BEHAV3D_E2E_DEVICE=cpu runs it")
    cp = DEVICES.get("cellpose v3")
    if cp and "cpu" not in cp["actual"].lower():
        out.append("Cellpose v3 on CPU: not taken (GPU used); BEHAV3D_E2E_DEVICE=cpu runs it")
    sam = [d["actual"].lower() for k, d in DEVICES.items() if k.startswith("cellpose-sam")]
    if not any("cuda" in a for a in sam):
        out.append("Cellpose-SAM on CUDA, and the cpsam 3D case: not taken (no CUDA GPU here)")
    return out
DESELECTED = []       # node ids deselected by --smoke/--quick, for the summary
KNOWN_CASES = set()   # case names of every collected e2e test (set by conftest)


# ─────────────────────────────────────────────────────────────────────────────
# code <-> test sync manifest (strict: any edit to an e2e-executed file flags its test part)
# ─────────────────────────────────────────────────────────────────────────────
AREA_RULES = [
    ("preprocessing/segmentation/", "segmentation"),
    ("preprocessing/tracking/", "tracking"),
    ("features/", "features"),
    ("analysis/", "analysis"),
    ("editing/", "editing"),
    ("napari/", "ui"),
    ("io/", "io"),
    ("core/", "core"),
    ("", "other"),
]
# Files the e2e path reads but never runs as Python in this process: (glob, case-name prefixes
# that use them). They are hashed like the rest; their hashes refresh when one of those cases ran.
EXTRA = [
    ("behav3d/preprocessing/tracking/models/*.json", ("track-btrack", "test_app_chain")),
    ("behav3d/preprocessing/segmentation/models/cellpose_*", ("cellpose-v3", "test_openmp_runtime_clash")),
    ("behav3d/preprocessing/segmentation/_cpsam_worker.py", ("cellpose-sam",)),
    # the installer's OpenMP check, run as a script by test_openmp_runtime_clash
    ("installation/openmp_check.py", ("test_openmp_runtime_clash",)),
]
MAX_CASES_LISTED = 12


def area_of(rel):
    inner = rel.replace("\\", "/").split("behav3d/", 1)[-1]
    for prefix, area in AREA_RULES:
        if inner.startswith(prefix):
            return area
    return "other"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extra_files():
    """{rel: case prefixes} for the EXTRA globs that exist."""
    out = {}
    for pattern, prefixes in EXTRA:
        for path in sorted(REPO.glob(pattern)):
            if path.is_file():
                out[os.path.relpath(path, REPO)] = prefixes
    return out


def case_of(nodeid):
    """``test_e2e_pipeline.py::test_stage[pc::features]`` -> ``pc``; other tests -> their
    function name (without parameters)."""
    func = nodeid.rsplit("::", 1)[-1] if "[" not in nodeid else nodeid.split("[", 1)[0].rsplit("::", 1)[-1]
    if func == "test_stage" and "[" in nodeid:
        return nodeid.split("[", 1)[1].rstrip("]").split("::", 1)[0]
    return func


class ExecutedFiles:
    """Which ``behav3d`` source files each e2e case executes (Python 3.12 ``sys.monitoring``,
    PY_START). Each code object reports once and is disabled; ``begin()`` re-arms them for the
    next test, so every case that runs a file is recorded at a cost of one callback per code
    object per test.

    Started from ``pytest_configure`` so module-level code run while the e2e test files are
    collected is recorded too (as the pseudo-case ``(collection)``). A test's files count only if
    the test passed or xfailed: a skipped case never ran its checks."""

    TOOL = 4
    COLLECTION = "(collection)"
    IMPORT = "(import)"       # module-level code: runs once per process, for whichever test imports first

    def __init__(self):
        self.files = {}           # rel -> set(case)
        self.cases = set()        # cases with at least one passed/xfailed test
        self.tests = 0            # e2e tests seen (any outcome)
        self.active = False
        self.error = None         # why recording could not start (fails the session)
        self.current = None
        self.collecting = False
        self.collection = set()   # files whose code ran during collection
        self.imports = set()      # files whose module-level code ran (any test outcome)
        self._pending = set()

    def start(self, collecting=False):
        if self.active or self.error:
            return
        mon = getattr(sys, "monitoring", None)
        if mon is None:
            self.error = "sys.monitoring is not available (Python < 3.12)"
            return
        import importlib.util

        spec = importlib.util.find_spec("behav3d")        # locate without importing it
        where = Path(spec.origin).resolve() if spec and spec.origin else None
        if where is None or PKG.resolve() not in where.parents:
            self.error = f"behav3d is imported from {where}, not from this repository ({PKG})"
            return
        try:
            mon.use_tool_id(self.TOOL, "behav3d-e2e")
        except ValueError:
            self.error = f"sys.monitoring tool id {self.TOOL} is taken (a coverage tool?)"
            return
        pkg = str(PKG) + os.sep

        def on_start(code, offset):
            fn = code.co_filename
            if fn.startswith(pkg):
                if code.co_name == "<module>":
                    self.imports.add(os.path.relpath(fn, REPO))
                if self.current is not None:
                    self._pending.add(os.path.relpath(fn, REPO))
                elif self.collecting:
                    self.collection.add(os.path.relpath(fn, REPO))
            return mon.DISABLE

        mon.register_callback(self.TOOL, mon.events.PY_START, on_start)
        mon.set_events(self.TOOL, mon.events.PY_START)
        self.collecting = collecting
        self.active = True

    def begin(self, nodeid):
        self.start()
        self.collecting = False
        self.current = case_of(nodeid)
        self._pending = set()
        if self.active:
            sys.monitoring.restart_events()

    def end(self, kept):
        """``kept``: the test passed or xfailed (its checks ran)."""
        if kept and self.current is not None:
            for rel in self._pending:
                self.files.setdefault(rel, set()).add(self.current)
            self.cases.add(self.current)
        self.tests += 1
        self.current = None
        self._pending = set()

    def merge_collection(self):
        """Count collection-time code and module-level code (only for e2e-only runs: elsewhere
        other test files imported it too) as used by every e2e run."""
        if not self.cases:
            return
        for rel in self.collection:
            self.files.setdefault(rel, set()).add(self.COLLECTION)
        for rel in self.imports:
            self.files.setdefault(rel, set()).add(self.IMPORT)
        self.cases |= {self.COLLECTION, self.IMPORT}

    def stop(self):
        mon = getattr(sys, "monitoring", None)
        if mon is None or not self.active:
            return
        mon.set_events(self.TOOL, 0)
        mon.register_callback(self.TOOL, mon.events.PY_START, None)
        mon.free_tool_id(self.TOOL)
        self.active = False


EXECUTED = ExecutedFiles()


def load_manifest():
    if not MANIFEST.exists():
        return {}
    return json.loads(MANIFEST.read_text(encoding="utf-8")).get("files", {})


def _review_hint(entry):
    cases = entry.get("cases") or []
    shown = ", ".join(cases[:MAX_CASES_LISTED]) + (f" (+{len(cases) - MAX_CASES_LISTED} more)"
                                                   if len(cases) > MAX_CASES_LISTED else "")
    note = (" (its module-level code runs on import and can affect every e2e case)"
            if ExecutedFiles.IMPORT in cases else "")
    return f"[{entry.get('area', '?')}] review/update the e2e checks of: {shown or 'the cases that use it'}{note}"


def manifest_problems():
    """``[message]`` for every covered file that changed, disappeared, or (EXTRA) is new."""
    files = load_manifest()
    if not files:
        return [f"{MANIFEST.name} is missing or empty: run test/run_tests.sh --update-manifest"]
    out = []
    for rel, entry in sorted(files.items()):
        p = REPO / rel
        if not p.exists():
            out.append(f"{rel} was removed or renamed -> {_review_hint(entry)}")
        elif file_hash(p) != entry["sha256"]:
            out.append(f"{rel} changed -> {_review_hint(entry)}")
    for rel in sorted(set(extra_files()) - set(files)):
        out.append(f"{rel} is new and not in the manifest -> add a check for it, then update")
    return out


def unlisted_executed():
    files = load_manifest()
    return sorted(f for f in EXECUTED.files if f not in files)


def changed_executed():
    """Files this run executed whose hash differs from the manifest (a -k run included)."""
    files = load_manifest()
    return sorted(f"{rel} changed -> {_review_hint(files[rel])}" for rel in EXECUTED.files
                  if rel in files and (REPO / rel).exists()
                  and file_hash(REPO / rel) != files[rel].get("sha256"))


def update_manifest():
    """Refresh the manifest from this run. Only files a case of this run executed (or an EXTRA
    file used by a case that ran) get a fresh hash and case list, and an edited file only when
    every case recorded for it ran; every other entry keeps its old hash, so a smaller tier or a
    -k run cannot approve edits for cases it never ran. Returns
    ``(changes, not_refreshed)`` lines for the terminal."""
    old = load_manifest()
    extras = extra_files()
    new, changes, not_refreshed = {}, [], []
    known = KNOWN_CASES | {ExecutedFiles.COLLECTION, ExecutedFiles.IMPORT}
    gone = sorted({c for e in old.values() for c in e.get("cases", [])} - known) if KNOWN_CASES else []
    changes += [f"- case {c} no longer exists (dropped from the manifest)" for c in gone]
    for entry in old.values():          # a renamed/removed case must not block approval forever
        entry["cases"] = [c for c in entry.get("cases", []) if c not in gone]
    ran_extra = {rel for rel, prefixes in extras.items()
                 if any(c.startswith(pr) for c in EXECUTED.cases for pr in prefixes)}
    for rel in sorted(set(old) | set(EXECUTED.files) | set(extras)):
        path = REPO / rel
        if not path.exists():
            if rel in old:
                changes.append(f"- {rel} (gone)")
            continue
        stale = {c for c in old.get(rel, {}).get("cases", []) if c not in EXECUTED.cases}
        edited = rel in old and file_hash(path) != old[rel]["sha256"]
        if (rel in EXECUTED.files or rel in ran_extra) and edited and stale:
            # an edited file is approved only when every case that used it ran in this run
            new[rel] = old[rel]
            not_refreshed.append(f"! {rel} changed, but these cases of it did not run here: "
                                 f"{', '.join(sorted(stale))} (unavailable backend? approve it on a "
                                 f"machine that runs them); {_review_hint(old[rel])}")
        elif rel in EXECUTED.files or rel in ran_extra:
            cases = set(EXECUTED.files.get(rel, set()))
            if rel in ran_extra:
                cases |= {c for c in EXECUTED.cases if any(c.startswith(pr) for pr in extras[rel])}
            # keep cases recorded earlier by cases that did not run now
            cases |= {c for c in old.get(rel, {}).get("cases", []) if c not in EXECUTED.cases}
            new[rel] = {"area": area_of(rel), "cases": sorted(cases), "sha256": file_hash(path)}
            if rel not in old:
                changes.append(f"+ {rel} [{new[rel]['area']}]")
            elif old[rel]["sha256"] != new[rel]["sha256"]:
                changes.append(f"~ {rel} [{new[rel]['area']}]")
        elif rel in old:
            new[rel] = old[rel]
            if file_hash(path) != old[rel]["sha256"]:
                not_refreshed.append(f"! {rel} changed but none of its cases ran: run the tier "
                                     f"that covers {_review_hint(old[rel])}")
        else:
            not_refreshed.append(f"! {rel} is new; its cases did not run in this tier")
    MANIFEST.write_text(json.dumps({
        "about": "Files the end-to-end tests run or read, with hashes and the e2e cases that use "
                 "them. An edit to one makes test_e2e_in_sync fail until those cases' checks are "
                 "reviewed/updated and test/run_tests.sh --update-manifest is run.",
        "files": new,
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return changes, not_refreshed


# ─────────────────────────────────────────────────────────────────────────────
# small helpers shared by the test files
# ─────────────────────────────────────────────────────────────────────────────
def rmtree_writable(path):
    from _e2e_synth import make_writable

    if Path(path).exists():
        make_writable(path)
        shutil.rmtree(path, ignore_errors=True)
