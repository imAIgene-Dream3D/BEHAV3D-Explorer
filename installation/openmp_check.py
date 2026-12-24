#!/usr/bin/env python3
"""OpenMP runtime check for a BEHAV3D environment.

Run it with the Python of the environment you want to check:

    <env python> openmp_check.py --clash            # scikit-learn + torch + KMeans + HMM, >1 thread
    <env python> openmp_check.py --single-runtime   # exactly one OpenMP library after sklearn + torch
    <env python> openmp_check.py --btrack           # btrack (cvxopt) next to sklearn/torch; report only

Exit code 0 = pass, anything else = fail. The last line printed is a one-line summary.

Why: BEHAV3D runs scikit-learn (PC, APOC, HMM) and PyTorch (Cellpose, ConvPaint) in one process.
If two OpenMP runtimes are loaded (for example conda-forge's llvm-openmp and the libomp bundled
with a pip torch wheel), using one after the other with more than one thread crashes or hangs.
With OMP_NUM_THREADS=1 the problem is hidden, so the caller should remove OMP_NUM_THREADS,
MKL_NUM_THREADS and KMP_DUPLICATE_LIB_OK from the environment before running this check.

The work runs in a child process (this same file, same Python), so a crash or a hang is reported
as a normal failure line instead of ending this script. Standard library only at module level;
the scientific packages are imported in the child.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys

MODES = ("clash", "single-runtime", "btrack")
DEFAULT_TIMEOUT_S = 150          # below the 180 s the installer and the e2e test allow the whole check
HIDING_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "KMP_DUPLICATE_LIB_OK")


def _step(name):
    """Progress marker for the parent (the last one printed is where a crash happened)."""
    print("STEP " + name, flush=True)


# -----------------------------------------------------------------------------------------------
# Child side: the actual work. Imports happen here only.
# -----------------------------------------------------------------------------------------------

def _child_clash():
    _step("import behav3d")
    import behav3d  # noqa: F401  (the app imports it first; part of the measured crash)
    _step("import sklearn.ensemble, torch")
    import numpy as np
    import sklearn.ensemble  # noqa: F401
    import torch
    _step("torch matmul")
    a = torch.rand(2000, 2000)
    float((a @ a).sum())
    float(torch.rand(4000000).exp().sum())
    _step("KMeans")
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(0)
    KMeans(n_clusters=8, n_init=4, random_state=0).fit(rng.random((20000, 16)))
    _step("GaussianHMM")
    from hmmlearn.hmm import GaussianHMM
    GaussianHMM(n_components=3, n_iter=10, random_state=0).fit(rng.random((3000, 4)))
    return "torch, KMeans and GaussianHMM ran"


def _child_single_runtime():
    _step("import sklearn, torch")
    import sklearn  # noqa: F401
    import torch  # noqa: F401
    _step("threadpoolctl")
    from threadpoolctl import threadpool_info
    libs = sorted({os.path.realpath(i["filepath"]) for i in threadpool_info()
                   if i.get("user_api") == "openmp"})
    print("OPENMP " + " | ".join(libs), flush=True)
    if len(libs) != 1:
        raise SystemExit(3)
    return "one OpenMP library: " + libs[0]


def _child_btrack():
    _step("import btrack")
    import btrack  # noqa: F401  (pulls in cvxopt, which bundles its own libgomp)
    _step("import sklearn, torch")
    import numpy as np
    import torch
    float((torch.rand(1000, 1000) @ torch.rand(1000, 1000)).sum())
    _step("KMeans")
    from sklearn.cluster import KMeans
    KMeans(n_clusters=8, n_init=4, random_state=0).fit(np.random.default_rng(0).random((20000, 16)))
    return "btrack, torch and KMeans ran"


CHILD_WORK = {"clash": _child_clash, "single-runtime": _child_single_runtime, "btrack": _child_btrack}


def run_child(mode):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    message = CHILD_WORK[mode]()
    print("DONE " + message, flush=True)
    return 0


# -----------------------------------------------------------------------------------------------
# Parent side: start the child, wait (with a timeout), print one summary line.
# -----------------------------------------------------------------------------------------------

def _describe_exit(code):
    if code is None:
        return "timed out (hang)"
    if code < 0:
        try:
            return "crashed with signal %d (%s)" % (-code, signal.Signals(-code).name)
        except (ValueError, AttributeError):
            return "crashed with signal %d" % -code
    return "exited with code %d" % code


def run_parent(mode, timeout):
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    argv = [sys.executable, os.path.abspath(__file__), "--_child", mode]
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", **kwargs)
    try:
        out, err = proc.communicate(timeout=timeout)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, check=False)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
        out, err = proc.communicate()
        code = None

    lines = (out or "").splitlines()
    steps = [ln[5:] for ln in lines if ln.startswith("STEP ")]
    done = [ln[5:] for ln in lines if ln.startswith("DONE ")]
    omp = [ln[7:] for ln in lines if ln.startswith("OPENMP ")]
    hidden = [v for v in HIDING_VARS if os.environ.get(v)]
    note = (" [note: %s set, which can hide the problem]" % ", ".join(hidden)) if hidden else ""

    if code == 0 and done:
        print("openmp_check --%s: PASS (%s)%s" % (mode, done[-1], note))
        return 0
    tail = "\n".join((err or "").strip().splitlines()[-15:])
    if tail:
        print(tail)
    where = (" at step '%s'" % steps[-1]) if steps else ""
    extra = (" ; OpenMP libraries: %s" % omp[-1]) if omp else ""
    print("openmp_check --%s: FAIL (child %s%s%s)%s"
          % (mode, _describe_exit(code), where, extra, note))
    return 1 if code in (0, None) else (code if code > 0 else 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenMP runtime check for a BEHAV3D environment")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--clash", action="store_true",
                       help="behav3d + scikit-learn + torch matmul + KMeans + GaussianHMM")
    group.add_argument("--single-runtime", action="store_true",
                       help="exactly one OpenMP library after importing scikit-learn and torch")
    group.add_argument("--btrack", action="store_true",
                       help="btrack (cvxopt) + torch + KMeans; reported, not a gate")
    group.add_argument("--_child", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                        help="seconds before the check counts as a hang (default %(default)s)")
    args = parser.parse_args(argv)
    if args._child:
        return run_child(args._child)
    mode = "clash" if args.clash else ("single-runtime" if args.single_runtime else "btrack")
    return run_parent(mode, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
