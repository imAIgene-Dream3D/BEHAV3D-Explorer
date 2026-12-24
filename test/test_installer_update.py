"""Unit tests for the installer's update mode (installation/install_behav3d.py) and
installation/openmp_check.py.

Offline: no conda/mamba is run. Commands go to a fake runner; the environment's state comes from
sanitized fixtures in test/fixtures/installer/ (captured read-only from two real environments,
paths replaced by <PREFIX>/<REPO>/<HOME>):
  behav3d_list.json        `mamba list --json` (shared by both envs: behav3d_updtest is a clone)
  behav3d_probe.json       the installer's probe in `behav3d` (pip torch, pip-shadowed numpy/scipy)
  behav3d_updtest_probe.json  the same in `behav3d_updtest` (also duplicate dist-infos)
  solve_torch_behav3d.json the torch step's `install --dry-run --json` solve on `behav3d`
"""
import ast
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALLER = REPO / "installation" / "install_behav3d.py"
OMP_CHECK = REPO / "installation" / "openmp_check.py"
FIX = Path(__file__).resolve().parent / "fixtures" / "installer"
PROJECT = "<REPO>"

# SmartMicroscopy's list (install_smartmicroscopy.py REQUIRED_BEHAV3D_FUNCTIONS)
SMI_REQUIRED = (
    "print_header", "print_step", "print_success", "print_warning", "print_error", "print_info",
    "get_platform", "run_command", "get_gpu_info", "print_system_info", "find_conda",
    "install_miniforge", "check_windows_long_paths", "get_package_manager", "check_env_exists",
    "create_conda_environment", "get_conda_run_prefix", "install_opencl_backend",
    "install_pytorch", "install_cellpose", "install_convpaint", "install_behav3d_package",
    "fix_freetype_windows", "fix_icu_for_pyqt6_windows", "verify_installation",
)


def load_module(path=INSTALLER, name="behav3d_installer"):
    """Load the way SmartMicroscopy does (spec_from_file_location)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def m():
    return load_module()


@pytest.fixture(scope="module")
def probe_ns():
    """PROBE_CODE's functions, run in this interpreter (it has packaging)."""
    ns = {"__name__": "behav3d_probe"}
    exec(compile(load_module().PROBE_CODE, "probe", "exec"), ns)
    return ns


def fixture(name):
    return json.loads((FIX / name).read_text())


def deps_of(m):
    return m.load_environment_yml()


def state_from_fixtures(m, env="behav3d"):
    """The state collect_env_state() builds, from the recorded listing and probe."""
    probe = fixture(f"{env}_probe.json")
    return {"prefix": "<PREFIX>", "python_exe": "<PREFIX>/bin/python", "python": probe["python"],
            "dists": probe["dists"], "spec_ok": probe["spec_ok"], "ver_ok": probe["ver_ok"],
            "conda": m.records_from_list(fixture("behav3d_list.json")),
            "behav3d": probe["behav3d"], "omp": probe["omp"]}


def conda_dist(name, version):
    return {"name": name, "version": version, "installer": "conda", "path": f"<PREFIX>/{name}"}


def pip_dist(name, version):
    return {"name": name, "version": version, "installer": "pip", "path": f"<PREFIX>/{name}-pip"}


def cf_record(name, version, build):
    return {"name": name, "version": version, "build_string": build, "channel": "conda-forge",
            "base_url": "https://conda.anaconda.org/conda-forge"}


def good_state(m, cuda=False):
    """An up-to-date environment: the behav3d fixture with conda-forge torch and every check ok."""
    st = copy.deepcopy(state_from_fixtures(m))
    for res in st["spec_ok"].values():
        res["status"] = "ok"
    for key in st["ver_ok"]:
        st["ver_ok"][key] = "ok"
    st["dists"]["torch"] = [conda_dist("torch", "2.15.0")]
    st["dists"]["torchvision"] = [conda_dist("torchvision", "0.29.2")]
    st["dists"].pop("torchaudio", None)
    build = "cuda129_generic_py312_h0_201" if cuda else "cpu_generic_py312_h6ee3779_4"
    st["conda"]["pytorch"] = cf_record("pytorch", "2.15.0", build)
    st["conda"]["torchvision"] = cf_record("torchvision", "0.29.2", "cpu_py312_haae3838_2")
    st["dists"]["napari-track-classes"] = st["dists"]["napari-track-classes"][:1]
    return st


def plan(m, state, system="Darwin", gpu=None, force_cpu=False, **opts):
    opts.setdefault("env", {})
    return m.plan_update(state, deps_of(m), system, gpu or {"recommended": "mps"}, force_cpu,
                         PROJECT, opts)


def kinds(p):
    return [a.kind for a in p.actions]


# ─────────────────────────────────────────────────────────────────────────────
# stdlib only, Python 3.8, SmartMicroscopy compatibility
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("path", [INSTALLER, OMP_CHECK])
def test_top_level_imports_are_stdlib(path):
    tree = ast.parse(path.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    names.discard("__future__")
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)


def _runtime_nodes(tree):
    """Every node except those inside annotations."""
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for a in args.args + args.kwonlyargs + args.posonlyargs + [args.vararg, args.kwarg]:
                if a is not None and a.annotation is not None:
                    skip.update(id(n) for n in ast.walk(a.annotation))
            if node.returns is not None:
                skip.update(id(n) for n in ast.walk(node.returns))
        elif isinstance(node, ast.AnnAssign):
            skip.update(id(n) for n in ast.walk(node.annotation))
    return [n for n in ast.walk(tree) if id(n) not in skip]


def _py38_problems(src):
    tree = ast.parse(src, feature_version=(3, 8))
    problems = []
    for node in _runtime_nodes(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("removeprefix", "removesuffix"):
            problems.append(f"line {node.lineno}: str.{node.attr} (3.9+)")
        if isinstance(node, ast.Attribute) and node.attr == "cache" and \
                isinstance(node.value, ast.Name) and node.value.id == "functools":
            problems.append(f"line {node.lineno}: functools.cache (3.9+)")
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and \
                node.value.id in ("list", "dict", "tuple", "set", "type"):
            problems.append(f"line {node.lineno}: {node.value.id}[...] at runtime (3.9+)")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr) and \
                any(isinstance(side, ast.Dict) or (isinstance(side, ast.Call) and
                                                   getattr(side.func, "id", "") == "dict")
                    for side in (node.left, node.right)):
            problems.append(f"line {node.lineno}: dict | merge (3.9+)")
    return problems


@pytest.mark.parametrize("which", ["installer", "openmp_check", "probe"])
def test_python38_floor(which):
    src = {"installer": INSTALLER.read_text(), "openmp_check": OMP_CHECK.read_text(),
           "probe": load_module().PROBE_CODE}[which]
    assert _py38_problems(src) == []
    if which != "probe":
        assert "from __future__ import annotations" in src


def test_py38_checker_catches_examples():
    bad = "x = 'a'.removeprefix('b')\ny = list[int]\nz = {} | {'a': 1}\nimport functools\nfunctools.cache(len)\n"
    assert len(_py38_problems(bad)) == 4
    assert _py38_problems("def f(a: list[int]) -> dict[str, int]:\n    return {}\n") == []


def test_imports_and_plans_with_isolated_stdlib_python(tmp_path):
    """-I -S: no site-packages, so any third-party import at module level would fail."""
    code = f"""
import importlib.util, json
spec = importlib.util.spec_from_file_location("b3d", {str(INSTALLER)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
probe = json.load(open({str(FIX / 'behav3d_probe.json')!r}))
state = {{"python": probe["python"], "dists": probe["dists"], "spec_ok": probe["spec_ok"],
         "ver_ok": probe["ver_ok"], "behav3d": probe["behav3d"],
         "conda": m.records_from_list(json.load(open({str(FIX / 'behav3d_list.json')!r})))}}
p = m.plan_update(state, m.load_environment_yml(), "Darwin", {{"recommended": "mps"}}, False, "<REPO>", {{"env": {{}}}})
print([a.kind for a in p.actions])
"""
    res = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True,
                         cwd=tmp_path, timeout=120)
    assert res.returncode == 0, res.stderr
    assert "torch" in res.stdout


def test_smi_style_load_and_env_name_at_call_time(m, monkeypatch):
    assert not [n for n in SMI_REQUIRED if not hasattr(m, n)]
    m.ENV_NAME = "x"   # what SmartMicroscopy does after loading
    calls = []

    def fake(argv, **kw):
        calls.append([str(a) for a in argv])
        if argv[1:3] == ["env", "list"]:
            return m.RunResult(0, json.dumps({"envs": ["/r", "/r/envs/behav3d", "/r/envs/x"]}), "", False)
        if argv[1:2] == ["info"]:
            return m.RunResult(0, json.dumps({"root_prefix": "/r"}), "", False)
        if argv[1:2] == ["list"]:
            return m.RunResult(0, json.dumps([]), "", False)
        return m.RunResult(0, "", "", False)
    monkeypatch.setattr(m, "run_argv", fake)
    monkeypatch.setattr(m, "get_package_manager", lambda: "/r/condabin/mamba")
    assert m.env_prefix("/r/condabin/conda") == "/r/envs/x"
    assert m.get_conda_run_prefix("c", m.ENV_NAME).endswith("run -n x")
    monkeypatch.setattr(m, "run_probe", lambda py, req, prefix=None: {"python": "3.12", "dists": {}})
    monkeypatch.setattr(m.Path, "exists", lambda self: True)
    m.collect_env_state("/r/condabin/conda")
    assert ["/r/condabin/mamba", "list", "-p", "/r/envs/x", "--json"] in calls


def test_check_env_exists_uses_its_argument(m, monkeypatch):
    m.ENV_NAME = "behav3d"
    monkeypatch.setattr(m, "get_package_manager", lambda: "/r/condabin/mamba")
    monkeypatch.setattr(m, "run_argv", lambda argv, **kw: m.RunResult(
        0, json.dumps({"envs": ["/r", "/r/envs/SMI"]}) if argv[1:2] == ["env"] else "{}", "", False))
    assert m.check_env_exists("c", "SMI") is True
    assert m.check_env_exists("c", "behav3d") is False
    assert m.check_env_exists("c", "SM") is False       # exact folder name, not a substring


def test_pick_env_prefix_prefers_root_envs_and_warns(m):
    envs = ["/other/envs/behav3d", "/root", "/root/envs/behav3d"]
    prefix, warning = m.pick_env_prefix(envs, "behav3d", "/root")
    assert prefix == "/root/envs/behav3d" and "Several environments" in warning
    assert m.pick_env_prefix(envs, "base", "/root") == ("/root", None)
    assert m.pick_env_prefix(envs, "missing", "/root") == (None, None)


@pytest.mark.parametrize("info, root", [
    ({"root_prefix": "/c", "envs_dirs": ["/c/envs"]}, "/c"),                     # conda
    ({"base environment": "/mf", "envs directories": ["/mf/envs"]}, "/mf"),     # mamba 2 / micromamba
])
def test_manager_info_root_prefix(m, monkeypatch, info, root):
    monkeypatch.setattr(m, "run_argv", lambda argv, **kw: m.RunResult(0, json.dumps(info), "", False))
    assert m.manager_info("/bin/mgr")["root_prefix"] == root


# ─────────────────────────────────────────────────────────────────────────────
# parsing
# ─────────────────────────────────────────────────────────────────────────────
def test_yml_parser_matches_yaml(m):
    yaml = pytest.importorskip("yaml")
    path = REPO / "installation" / "environment.yml"
    ref = yaml.safe_load(path.read_text())
    ours = m.parse_environment_yml(path.read_text())
    conda_ref = [d for d in ref["dependencies"] if isinstance(d, str)]
    pip_ref = next(d["pip"] for d in ref["dependencies"] if isinstance(d, dict))
    assert ours["conda"] == conda_ref
    assert ours["pip"] == pip_ref
    assert ours["channels"] == ref["channels"] and ours["name"] == ref["name"]
    assert ours["python"] == "3.12"


def test_yml_parser_comments_and_quotes(m):
    text = ("name: x\ndependencies:\n  - python=3.11  # comment\n  - 'numpy>=2'\n"
            "  - pip:\n    - \"a[b]>=1,<2\"  # c\n    - c\n  - d\n")
    out = m.parse_environment_yml(text)
    assert out["conda"] == ["python=3.11", "numpy>=2", "d"]
    assert out["pip"] == ["a[b]>=1,<2", "c"]
    assert out["python"] == "3.11"


@pytest.mark.parametrize("spec, expected", [
    ("numpy>=2.0,<2.1", ("numpy", ">=2.0,<2.1")),
    ("jupyter >=1.0", ("jupyter", ">=1.0")),
    ("python=3.12", ("python", "==3.12.*")),
    ("foo==1.2", ("foo", "==1.2")),
    ("foo 1.2", ("foo", "==1.2")),
    ("foo=1.2.*", ("foo", "==1.2.*")),
    ("threadpoolctl", ("threadpoolctl", "")),
    ("blas=*=openblas", ("blas", None)),
    ("foo>=1|<0.5", ("foo", None)),
    ("pytorch=*=cuda*", ("pytorch", None)),
    ("jupyter_client>=8.0", ("jupyter-client", ">=8.0")),
])
def test_conda_spec_to_pep440(m, spec, expected):
    assert m.conda_spec_to_pep440(spec) == expected


@pytest.mark.parametrize("spec", ["numpy>=2.0,<2.1", "jupyter >=1.0", "blas=*=openblas",
                                  "napari[pyqt6]>=0.9.2,<0.10"])
def test_argv_keeps_each_spec_as_one_item(m, spec):
    argv = m.conda_install_argv("mamba", "/p", [spec], ["python=3.12"])
    assert m.normalize_spec(spec) in argv
    assert argv.count(m.normalize_spec(spec)) == 1
    assert len(argv) == 9    # mamba install -p /p -c conda-forge -y <spec> python=3.12


def test_conda_to_dists_name_map(m):
    assert m.conda_to_dists("pytorch") == ("torch",)
    assert m.conda_to_dists("matplotlib-base") == ("matplotlib",)
    assert "opencv-python-headless" in m.conda_to_dists("py-opencv")
    assert m.conda_to_dists("scikit-image") == ("scikit-image",)


def test_parse_solve_fixture(m):
    solve = m.parse_solve((FIX / "solve_torch_behav3d.json").read_text())
    assert solve["success"]
    assert {"pytorch", "torchvision", "libtorch"} <= {r["name"] for r in solve["link"]}
    assert [r["name"] for r in solve["unlink"]] == ["libjpeg-turbo"]


def test_cuda_driver_and_label_index(m):
    assert m.parse_cuda_driver_version("| NVIDIA-SMI 570.1   Driver Version: 570.1   CUDA Version: 12.8 |") == "12.8"
    assert m.parse_cuda_driver_version("no gpu") is None
    assert m.pytorch_label_index("2.9.0+cu128") == "https://download.pytorch.org/whl/cu128"
    assert m.pytorch_label_index("2.9.0+cpu") == "https://download.pytorch.org/whl/cpu"
    assert m.pytorch_label_index("2.14.1") is None


# ─────────────────────────────────────────────────────────────────────────────
# the plan
# ─────────────────────────────────────────────────────────────────────────────
def test_plan_real_behav3d_fixture(m):
    p = plan(m, state_from_fixtures(m))
    assert "torch" in kinds(p)
    torch = next(a for a in p.actions if a.kind == "torch")
    assert torch.specs == ["pytorch", "torchvision"] and "pip" in torch.reason
    assert "extras" not in kinds(p) and "conda_install" not in kinds(p)
    assert not p.blockers
    text = " ".join(p.warnings)
    assert "numpy" in text and "scipy" in text            # pip-shadowed conda records: warned only


def test_plan_updtest_duplicates_only_warn(m):
    p = plan(m, state_from_fixtures(m, "behav3d_updtest"))
    assert not p.blockers
    assert any("More than one installed copy" in w and "ipykernel" in w for w in p.warnings)
    assert set(kinds(p)) <= {"torch", "pip_install"}


def test_plan_up_to_date_is_empty(m):
    p = plan(m, good_state(m))
    assert p.actions == [] and p.blockers == []


def test_plan_missing_and_outdated_conda_package(m):
    st = good_state(m)
    st["spec_ok"]["conda:h5py:h5py"]["status"] = "missing"
    st["conda"].pop("h5py")
    st["spec_ok"]["conda:pandas:pandas"].update(status="outdated", version="1.5.3")
    st["ver_ok"]["record:pandas"] = "outdated"
    p = plan(m, st)
    assert kinds(p) == ["conda_install"]
    assert p.actions[0].specs == ["pandas>=2.0", "h5py>=3.10"]


def test_plan_non_python_conda_package_outdated(m):
    st = good_state(m)
    st["conda"]["pocl"]["version"] = "1.0"
    st["spec_ok"]["conda:pocl:pocl"]["status"] = "missing"
    p = plan(m, st)
    assert p.actions == []        # pocl has no version rule: present is enough
    st["conda"].pop("pocl")
    assert kinds(plan(m, st)) == ["conda_install"]


def test_plan_shadowed_but_satisfied_conda_record(m):
    st = good_state(m)
    st["spec_ok"]["conda:scipy:scipy"].update(status="outdated", version="1.13.0", installer="pip")
    st["ver_ok"]["record:scipy"] = "ok"
    p = plan(m, st)
    assert p.actions == []
    assert any("scipy" in w and "pip copy" in w for w in p.warnings)


def test_plan_missing_and_outdated_pip_package(m):
    st = good_state(m)
    st["spec_ok"]["pip:btrack>=0.6"]["status"] = "missing"
    st["spec_ok"]["pip:vispy>=0.17,<0.18"].update(status="outdated", version="0.16.0")
    p = plan(m, st)
    assert kinds(p) == ["pip_install"]
    assert p.actions[0].specs == ["vispy>=0.17,<0.18", "btrack>=0.6"]


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
def test_plan_pip_torch_needs_torch_step(m, system):
    st = good_state(m)
    st["dists"]["torch"] = [pip_dist("torch", "2.14.1")]
    p = plan(m, st, system=system, gpu={"recommended": "cpu"})
    assert "torch" in kinds(p)


def test_plan_windows_pip_torch_is_left_alone(m):
    st = good_state(m)
    st["dists"]["torch"] = [pip_dist("torch", "2.9.0+cu128")]
    st["conda"].pop("pytorch")
    p = plan(m, st, system="Windows", gpu={"recommended": "cuda"})
    assert "torch" not in kinds(p) and "extras" not in kinds(p)


def test_plan_linux_cuda_wanted_but_cpu_build(m):
    st = good_state(m)
    gpu = {"recommended": "cuda", "cuda_driver_version": "12.8"}
    p = plan(m, st, system="Linux", gpu=gpu)
    torch = next(a for a in p.actions if a.kind == "torch")
    assert torch.specs[0] == "pytorch=*=cuda*" and "CUDA build is wanted" in torch.reason


def test_plan_forced_cpu_but_cuda_build(m):
    st = good_state(m, cuda=True)
    p = plan(m, st, system="Linux", gpu={"recommended": "cuda", "cuda_driver_version": "12.8"},
             force_cpu=True)
    torch = next(a for a in p.actions if a.kind == "torch")
    assert torch.specs[0] == "pytorch=*=cpu*" and "CPU-only" in torch.reason


def test_plan_missing_nomkl(m):
    st = good_state(m)
    st["conda"].pop("nomkl")
    p = plan(m, st)
    assert kinds(p) == ["extras"]
    assert p.actions[0].specs == ["igraph", "blas=*=openblas", "nomkl"]


def test_plan_missing_opencl_loader_linux(m):
    st = good_state(m)
    p = plan(m, st, system="Linux", gpu={"recommended": "cpu"})
    assert p.actions[0].kind == "extras" and p.actions[0].specs == ["ocl-icd-system"]


def test_plan_wrong_editable_path(m):
    st = good_state(m)
    st["behav3d"]["path"] = "<HOME>/<OTHER>/BEHAV3D-Explorer"
    p = plan(m, st)
    assert kinds(p) == ["behav3d"]
    assert kinds(plan(m, st, skip_behav3d=True)) == []


def test_plan_cellpose_convpaint_and_sam(m):
    st = good_state(m)
    st["spec_ok"]["cellpose"].update(status="outdated", version="4.0.1")
    st["spec_ok"]["convpaint"]["status"] = "missing"
    p = plan(m, st, with_cellpose_sam=True)
    assert kinds(p) == ["cellpose", "convpaint", "cellpose_sam"]


def test_plan_python_mismatch_is_a_blocker(m):
    st = good_state(m)
    st["python"] = "3.11"
    p = plan(m, st)
    assert p.blockers and "--reinstall" in p.blockers[0]


@pytest.mark.parametrize("env, driver, kind, warn", [
    ({}, "12.8", "cuda", False),
    ({}, "11.8", "cpu", True),
    ({"CONDA_OVERRIDE_CUDA": ""}, "12.8", "cpu", True),
    ({"CONDA_OVERRIDE_CUDA": "12.4"}, "11.0", "cuda", False),
])
def test_torch_variant_linux(m, env, driver, kind, warn):
    v = m.torch_variant("Linux", {"recommended": "cuda", "cuda_driver_version": driver}, False, env)
    assert v["kind"] == kind and bool(v["warning"]) == warn


def test_torch_variant_other_platforms(m):
    assert m.torch_variant("Darwin", {"recommended": "mps"}, False, {})["conda_spec"] == "pytorch"
    win = m.torch_variant("Windows", {"recommended": "cuda"}, False, {})
    assert win["pip_index"].endswith("/" + m.CUDA_VERSION)
    assert m.torch_variant("Windows", {"recommended": "cuda"}, True, {})["pip_index"].endswith("/cpu")


# ─────────────────────────────────────────────────────────────────────────────
# conda step: uninstall set and the preflight guard
# ─────────────────────────────────────────────────────────────────────────────
def solve_of(link=(), unlink=()):
    rec = lambda t: {"name": t[0], "version": t[1], "build_string": t[2] if len(t) > 2 else "b0",
                     "channel": "conda-forge"}
    return {"success": True, "link": [rec(t) for t in link], "unlink": [rec(t) for t in unlink],
            "message": ""}


def test_uninstall_set_from_recorded_solve(m):
    st = state_from_fixtures(m)
    solve = m.parse_solve((FIX / "solve_torch_behav3d.json").read_text())
    assert m.uninstall_set(solve, st, torch_action=True) == [
        "filelock", "mpmath", "sympy", "torch", "torchaudio", "torchvision"]
    # without the torch flag, torchaudio (not in the solve) stays
    assert "torchaudio" not in m.uninstall_set(solve, st, torch_action=False)


def run_guard(m, probe_ns, solve, state, uninstall, entries=None, system="Darwin"):
    """The guard as conda_action runs it, with the probe's functions run in-process."""
    req = m.breaks_request(solve, state, uninstall, deps_of(m))
    result = {"ver_ok": {c["key"]: probe_ns["spec_status"](c["version"], c["spec"])
                         for c in req.get("versions", [])}}
    if entries is not None:
        current = {}
        for name, _display, _inst, _req in entries:
            current.setdefault(name, next(d["version"] for d in state["dists"][name]))
        requirers = probe_ns["select_requirers"](entries, set(req["drop_pip"]), set(req["replaced"]))
        result["breaks"] = probe_ns["find_breaks"](requirers, current, req["after"])
    return m.guard_verdict(solve, state, system, uninstall, result)


def test_guard_recorded_torch_solve_applies(m, probe_ns):
    st = state_from_fixtures(m)
    solve = m.parse_solve((FIX / "solve_torch_behav3d.json").read_text())
    removal = m.uninstall_set(solve, st, torch_action=True)
    ok, reasons, changes = run_guard(m, probe_ns, solve, st, removal, entries=[
        ("cellpose", "cellpose", "pip", ["torch>=1.6", "numpy>=1.20,<2.1"]),
        ("torchvision", "torchvision", "pip", ["torch==2.14.1"]),
    ])
    assert ok, reasons
    assert "libjpeg-turbo 3.2.0 -> 3.2.2 (h4c53d1a_2)" in changes


def test_guard_python_change_skips(m, probe_ns):
    st = good_state(m)
    ok, reasons, _ = run_guard(m, probe_ns, solve_of([("python", "3.13.1")], [("python", "3.12.15")]), st, [])
    assert not ok and "Python would change" in reasons[0]


def test_guard_numpy_outside_yml_range_skips(m, probe_ns):
    st = good_state(m)
    ok, reasons, _ = run_guard(m, probe_ns, solve_of([("numpy", "2.1.3")], [("numpy", "2.0.2")]), st, [])
    assert not ok and "numpy would move to 2.1.3" in reasons[0]


def test_guard_nomkl_and_blas(m, probe_ns):
    st = good_state(m)
    ok, reasons, _ = run_guard(m, probe_ns, solve_of([("libblas", "3.11.0", "11_mkl")], [("nomkl", "1.0")]),
                               st, [])
    assert not ok and len(reasons) == 2


def test_guard_requirement_break_skips(m, probe_ns):
    st = good_state(m)
    st["dists"]["ipykernel"] = [conda_dist("ipykernel", "6.31.0")]
    st["dists"]["napari-console"] = [pip_dist("napari-console", "0.1.4")]
    entries = [("napari-console", "napari-console", "pip", ["ipykernel<7", "qtconsole!=4.7.6"]),
               ("ipykernel", "ipykernel", "conda", ["comm>=0.1.1"])]
    solve = solve_of([("ipykernel", "7.4.0")], [("ipykernel", "6.31.0")])
    ok, reasons, _ = run_guard(m, probe_ns, solve, st, [], entries)
    assert not ok and "napari-console requires ipykernel<7" in reasons[0]


def test_guard_link_only_new_dependency_applies(m, probe_ns):
    st = good_state(m)
    ok, reasons, changes = run_guard(m, probe_ns, solve_of([("libuv", "1.52.1")]), st, [], entries=[])
    assert ok and changes == ["libuv 1.52.1 (b0) new"]


def test_guard_removed_pip_torchvision_pin_is_not_a_break(m, probe_ns):
    """pip torchvision 0.24.0 pins torch==2.9.0 but is removed by this step: apply."""
    st = good_state(m)
    st["dists"]["torch"] = [pip_dist("torch", "2.9.0")]
    st["dists"]["torchvision"] = [pip_dist("torchvision", "0.24.0")]
    solve = solve_of([("pytorch", "2.15.0"), ("torchvision", "0.29.2")])
    removal = m.uninstall_set(solve, st, torch_action=True)
    assert removal == ["torch", "torchvision"]
    entries = [("torchvision", "torchvision", "pip", ["torch==2.9.0"]),
               ("torch", "torch", "pip", ["sympy>=1.13"])]
    ok, reasons, _ = run_guard(m, probe_ns, solve, st, removal, entries)
    assert ok, reasons
    # control: a dist that stays pins torch==2.9.0 -> skip
    st["dists"]["somepkg"] = [pip_dist("somepkg", "1.0")]
    ok, reasons, _ = run_guard(m, probe_ns, solve, st, removal,
                               entries + [("somepkg", "somepkg", "pip", ["torch==2.9.0"])])
    assert not ok and "somepkg requires torch==2.9.0" in reasons[0]


def test_guard_unlink_only_removal_of_required_package_skips(m, probe_ns):
    st = good_state(m)
    st["dists"]["foo"] = [conda_dist("foo", "1.0")]
    st["dists"]["bar"] = [pip_dist("bar", "2.0")]
    entries = [("bar", "bar", "pip", ["foo>=0.5", "baz; extra == 'test'"]),
               ("foo", "foo", "conda", [])]
    ok, reasons, _ = run_guard(m, probe_ns, solve_of([], [("foo", "1.0")]), st, [], entries)
    assert not ok and "foo would be removed" in reasons[0]
    # a requirement whose marker does not apply is not a break
    entries[0] = ("bar", "bar", "pip", ["foo>=0.5; extra == 'test'"])
    assert run_guard(m, probe_ns, solve_of([], [("foo", "1.0")]), st, [], entries)[0]


def test_guard_safety_net_pip_copy_not_removed(m, probe_ns):
    st = good_state(m)
    st["dists"]["scipy"] = [pip_dist("scipy", "1.17.1")]
    ok, reasons, _ = run_guard(m, probe_ns, solve_of([("scipy", "1.18.1")], [("scipy", "1.18.1")]), st, [])
    assert not ok and "scipy has a pip copy" in reasons[0]


def test_nvidia_orphans(probe_ns):
    entries = [("nvidia-cublas-cu12", "nvidia-cublas-cu12", "pip", []),
               ("nvidia-cudnn-cu12", "nvidia-cudnn-cu12", "pip", ["nvidia-cublas-cu12"]),
               ("nvidia-nccl-cu12", "nvidia-nccl-cu12", "pip", []),
               ("other", "other", "pip", ["nvidia-nccl-cu12"])]
    assert probe_ns["nvidia_orphans"](entries) == ["nvidia-cublas-cu12", "nvidia-cudnn-cu12"]


# ─────────────────────────────────────────────────────────────────────────────
# conda step with a fake runner: download first, uninstall loop, rollback
# ─────────────────────────────────────────────────────────────────────────────
class FakeEnv:
    """Fake manager + env Python. pip uninstall removes the first dist-info of the name (pip may
    pick the conda copy when it comes first); 'sticky' names never go away."""

    def __init__(self, m, dists, solve, fail_install=False, sticky=(), breaks_probe=True):
        self.m, self.dists, self.solve = m, copy.deepcopy(dists), solve
        self.fail_install, self.sticky, self.calls = fail_install, set(sticky), []
        self.breaks_probe = breaks_probe      # False: the requirement-check probe fails

    def run_argv(self, argv, **kw):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        rr = self.m.RunResult
        if "--dry-run" in argv and "--force-reinstall" in argv:     # restore preflight
            name = argv[-1].split("=")[0]
            rec = {"name": name, "version": "1", "build_string": "b", "channel": "conda-forge"}
            return rr(0, json.dumps({"success": True, "actions": {"LINK": [rec], "UNLINK": [rec]}}), "", False)
        if "--dry-run" in argv:
            return rr(0, json.dumps(self.solve), "", False)
        if argv[1:4] == ["-m", "pip", "download"]:
            dest = Path(argv[argv.index("-d") + 1])
            dest.mkdir(parents=True, exist_ok=True)
            (dest / (argv[argv.index("-d") + 2].replace("==", "-") + ".whl")).write_text("")
            return rr(0, "", "", False)
        if argv[1:4] == ["-m", "pip", "uninstall"]:
            name = argv[-1]
            if name not in self.sticky and self.dists.get(name):
                self.dists[name] = self.dists[name][1:]
            return rr(0, "", "", False)
        is_real_install = (argv[1] == "install" and "--download-only" not in argv
                           and "--force-reinstall" not in argv)
        if is_real_install and self.fail_install:
            return rr(1, "", "solver exploded", False)
        return rr(0, "", "", False)

    def run_probe(self, py, request, prefix=None):
        if "after" in request:
            return {"breaks": [], "ver_ok": {}} if self.breaks_probe else None
        return {"dists": copy.deepcopy(self.dists)}


def setup_fake(m, monkeypatch, tmp_path, fake):
    monkeypatch.setattr(m, "run_argv", fake.run_argv)
    monkeypatch.setattr(m, "run_probe", fake.run_probe)
    monkeypatch.setattr(m, "clobber_overlap", lambda *a, **k: [])
    monkeypatch.setattr(m, "get_package_manager", lambda: "/r/condabin/mamba")
    monkeypatch.setattr(m, "get_platform", lambda: "Darwin")
    return m.UpdateContext("/r/condabin/conda", deps_of(m))


def torch_state(m, tmp_path):
    st = good_state(m)
    st["prefix"], st["python_exe"] = str(tmp_path), str(tmp_path / "bin" / "python")
    st["dists"]["torch"] = [pip_dist("torch", "2.9.0+cpu")]
    st["dists"]["torchvision"] = [pip_dist("torchvision", "0.24.0+cpu")]
    st["dists"]["scipy"] = [conda_dist("scipy", "1.18.1"), pip_dist("scipy", "1.17.1")]
    st["conda"].pop("pytorch"), st["conda"].pop("torchvision")
    return st


TORCH_SOLVE = {"success": True, "actions": {
    "LINK": [{"name": "pytorch", "version": "2.15.0", "build_string": "cpu_generic_0", "channel": "conda-forge"},
             {"name": "torchvision", "version": "0.29.2", "build_string": "cpu_0", "channel": "conda-forge"},
             {"name": "scipy", "version": "1.18.1", "build_string": "py312h84b0c4e_1", "channel": "conda-forge"}],
    "UNLINK": [{"name": "scipy", "version": "1.18.1", "build_string": "py312h84b0c4e_1",
                "channel": "conda-forge"}]}}


def _index(calls, pred):
    return next(i for i, c in enumerate(calls) if pred(c))


def test_conda_action_success_order(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"])
    calls = fake.calls
    first_uninstall = _index(calls, lambda c: c[1:4] == ["-m", "pip", "uninstall"])
    real = _index(calls, lambda c: c[1] == "install" and "--dry-run" not in c and "--download-only" not in c
                  and "--force-reinstall" not in c)
    assert _index(calls, lambda c: "--dry-run" in c) < first_uninstall
    assert _index(calls, lambda c: "--download-only" in c and "--force-reinstall" not in c) < first_uninstall
    assert ["download", "--no-deps"] == calls[_index(calls, lambda c: "download" in c)][3:5]
    assert any(c[-2:] == ["--index-url", "https://download.pytorch.org/whl/cpu"] for c in calls
               if "download" in c)
    # the rollback cache for the conda copy: exact build, no pins
    restore_dl = calls[_index(calls, lambda c: "--force-reinstall" in c)]
    assert "--download-only" in restore_dl and restore_dl[-1] == "scipy=1.18.1=py312h84b0c4e_1"
    assert not any(p in restore_dl for p in ("nomkl", "python=3.12"))
    assert first_uninstall < real
    assert {"pytorch", "torchvision", "python=3.12", "numpy>=2.0,<2.1", "nomkl",
            "blas=*=openblas"} <= set(calls[real])
    assert not fake.dists["torch"] and not [d for d in fake.dists["scipy"] if d["installer"] == "pip"]


def test_force_reinstall_only_in_rollback_restore(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE, fail_install=True)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"])
    for c in fake.calls:
        if "--force-reinstall" in c:
            assert c[-1].count("=") == 2 and "nomkl" not in c, c
    src = INSTALLER.read_text()
    assert src.count('"--force-reinstall"') == 1      # only in conda_restore_argv


def test_uninstall_loop_aborts_before_conda(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE, sticky={"torchvision"})
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"]) is False
    tries = [c for c in fake.calls if c[1:4] == ["-m", "pip", "uninstall"] and c[-1] == "torchvision"]
    assert len(tries) == 3
    assert not any(c[1] == "install" and "--dry-run" not in c and "--download-only" not in c
                   and "--force-reinstall" not in c for c in fake.calls)
    # what was removed before the abort is put back
    assert any(c[1:4] == ["-m", "pip", "install"] and "scipy==1.17.1" in c for c in fake.calls)


def test_rollback_argvs_after_failed_install(m, monkeypatch, tmp_path):
    """pip picks scipy's conda copy first: both the pip and the conda copy are restored."""
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE, fail_install=True)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"]) is False
    wheels = str(ctx.backup_dir / "wheels" / "torch")
    py = st["python_exe"]
    # offline restore from the wheels downloaded before the removal
    assert [py, "-m", "pip", "install", "--no-deps", "--no-index", "--find-links", wheels,
            "torch==2.9.0+cpu"] in fake.calls
    assert [py, "-m", "pip", "install", "--no-deps", "--no-index", "--find-links", wheels,
            "scipy==1.17.1"] in fake.calls
    assert Path(wheels).is_dir()          # kept after a failure: the restore commands need it
    restore = ["/r/condabin/mamba", "install", "-p", str(tmp_path), "-c", "conda-forge", "-y",
               "--force-reinstall", "scipy=1.18.1=py312h84b0c4e_1"]
    assert restore in fake.calls
    preflight = restore[:-1] + ["--dry-run", "--json", restore[-1]]
    assert fake.calls.index(preflight) < fake.calls.index(restore)


def test_failed_download_leaves_no_backup_folder(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    plain = fake.run_argv
    monkeypatch.setattr(m, "run_argv", lambda argv, **kw: m.RunResult(1, "", "no network", False)
                        if "--download-only" in [str(a) for a in argv] else plain(argv, **kw))
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"]) is False
    assert ctx.backup_dir is None and not (tmp_path / "behav3d_update_backups").exists()
    assert not any(c[1:4] == ["-m", "pip", "uninstall"] for c in fake.calls)


def test_solve_failure_changes_nothing(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], {"success": False, "solver_problems": ["nothing provides cuda"]})
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    assert m.conda_action(ctx, st, "torch", ["pytorch=*=cuda*", "torchvision"]) is False
    assert len(fake.calls) == 1


def test_dry_run_only_solves(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    ctx.dry_run = True
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"])
    assert all("--dry-run" in c for c in fake.calls)
    assert ctx.backup_dir is None


# ─────────────────────────────────────────────────────────────────────────────
# pip steps
# ─────────────────────────────────────────────────────────────────────────────
def test_pip_constraint_content(m):
    st = state_from_fixtures(m)
    lines = m.pip_constraint_lines(st["dists"], deps_of(m))
    assert lines == ["torch==2.14.1", "torchvision==0.29.1", "numpy>=2.0,<2.1"]
    assert not any(l.split("=")[0].rstrip("<>!~") in ("setuptools", "wheel", "pip") for l in lines)


@pytest.mark.parametrize("system, refused", [("Darwin", True), ("Linux", True), ("Windows", False)])
def test_torch_dependent_steps_refuse_pip_torch(m, monkeypatch, tmp_path, capsys, system, refused):
    py = tmp_path / "python"
    py.write_text("")
    monkeypatch.setattr(m, "get_platform", lambda: system)
    monkeypatch.setattr(m, "env_prefix", lambda conda_path, env_name=None: str(tmp_path))
    monkeypatch.setattr(m, "python_in_prefix", lambda prefix: str(py))
    monkeypatch.setattr(m, "probe_dists", lambda py, prefix=None: {"torch": [pip_dist("torch", "2.9.0")]})
    calls = []
    monkeypatch.setattr(m, "run_argv", lambda argv, **kw: calls.append((argv, kw)) or m.RunResult(0, "", "", False))
    assert m.install_cellpose("c", {"recommended": "cpu"}) is (not refused)
    if refused:
        assert "torch must come from conda-forge" in capsys.readouterr().out and not calls
    else:
        argv, kw = calls[0]
        assert argv[-1] == m.CELLPOSE_INSTALL and "PIP_CONSTRAINT" in kw["env"]


# ─────────────────────────────────────────────────────────────────────────────
# verify: hard failures vs warnings
# ─────────────────────────────────────────────────────────────────────────────
def _verify_with(m, monkeypatch, tmp_path, state, system="Darwin", clash_ok=True):
    py = tmp_path / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("")
    monkeypatch.setattr(m, "get_platform", lambda: system)
    monkeypatch.setattr(m, "get_architecture", lambda: "arm64")
    monkeypatch.setattr(m, "env_prefix", lambda conda_path, env_name=None: str(tmp_path))
    monkeypatch.setattr(m, "python_in_prefix", lambda prefix: str(py))
    monkeypatch.setattr(m, "collect_env_state", lambda *a, **k: state)
    monkeypatch.setattr(m, "get_gpu_info", lambda: {"nvidia_gpu": False})

    def fake(argv, **kw):
        if str(argv[1]).endswith("openmp_check.py"):
            line = "openmp_check --clash: " + ("PASS (ok)" if clash_ok else "FAIL (child crashed)")
            return m.RunResult(0 if clash_ok else 1, line, "", False)
        if argv[1:4] == ["-m", "pip", "check"]:
            return m.RunResult(1, "czifile 2026.10.14 has requirement numpy>=2.1", "", False)
        return m.RunResult(0, "True", "", False)
    monkeypatch.setattr(m, "run_argv", fake)
    return m.verify_environment("c")


def test_verify_duplicates_only_warn(m, monkeypatch, tmp_path):
    st = state_from_fixtures(m, "behav3d_updtest")
    st["dists"]["torch"] = [conda_dist("torch", "2.15.0")]
    st["omp"] = {"lib_dir": "<PREFIX>/lib", "torch": [], "cvxopt": [], "prefix_lib": []}
    res = _verify_with(m, monkeypatch, tmp_path, st)
    assert res["hard_failures"] == [] and res["ok"]
    assert any("More than one installed copy" in w for w in res["warnings"])


def test_verify_openmp_failures_are_hard_on_macos_only(m, monkeypatch, tmp_path):
    st = state_from_fixtures(m, "behav3d")     # pip torch with its own libomp
    res = _verify_with(m, monkeypatch, tmp_path, st, clash_ok=False)
    assert res["hard_failures"] == ["static OpenMP check", "dynamic OpenMP check"]
    res = _verify_with(m, monkeypatch, tmp_path, st, system="Windows", clash_ok=False)
    assert res["hard_failures"] == []


def test_static_openmp_rule(m):
    omp = fixture("behav3d_probe.json")["omp"]
    assert m.static_openmp_problems(omp, "Darwin") == [
        "<PREFIX>/lib/python3.12/site-packages/torch/lib/libomp.dylib"]
    ok = dict(omp, torch=[{"path": "<PREFIX>/lib/python3.12/site-packages/torch/lib/libomp.dylib",
                           "realpath": "<PREFIX>/lib/libomp.dylib"}])
    assert m.static_openmp_problems(ok, "Darwin") == []


def test_openmp_check_env_strips_hiding_vars(m):
    env = m.openmp_check_env({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                              "KMP_DUPLICATE_LIB_OK": "TRUE", "PATH": "/bin"})
    assert env == {"PATH": "/bin", "QT_QPA_PLATFORM": "offscreen"}


# ─────────────────────────────────────────────────────────────────────────────
# Windows managers
# ─────────────────────────────────────────────────────────────────────────────
def test_bat_manager_resolves_to_exe(m, tmp_path):
    (tmp_path / "condabin").mkdir()
    (tmp_path / "Library" / "bin").mkdir(parents=True)
    (tmp_path / "Scripts").mkdir()
    bat = tmp_path / "condabin" / "mamba.bat"
    bat.write_text("")
    exe = tmp_path / "Library" / "bin" / "mamba.exe"
    exe.write_text("")
    assert m.resolve_manager_exe(str(bat)) == str(exe)
    conda_bat = tmp_path / "condabin" / "conda.bat"
    assert m.resolve_manager_exe(str(conda_bat)) == str(conda_bat)   # no conda.exe: stays .bat
    (tmp_path / "Scripts" / "conda.exe").write_text("")
    assert m.resolve_manager_exe(str(conda_bat)) == str(tmp_path / "Scripts" / "conda.exe")


def test_bat_quoting_and_rejection(m):
    s = m.cmd_quote_argv(["C:\\mf\\condabin\\mamba.bat", "install", "blas=*=openblas", "numpy>=2.0,<2.1"])
    assert s == '"C:\\mf\\condabin\\mamba.bat" "install" "blas=*=openblas" "numpy>=2.0,<2.1"'
    for bad in ('a"b', "50%"):
        with pytest.raises(ValueError):
            m.cmd_quote_argv(["mamba.bat", bad])


def test_run_argv_windows_bat_and_path(m, monkeypatch):
    seen = {}

    class FakePopen:
        def __init__(self, args, **kw):
            seen["args"], seen["kw"] = args, kw
            self.returncode, self.pid = 0, 1

        def communicate(self, input=None, timeout=None):
            return "out", ""
    monkeypatch.setattr(m, "get_platform", lambda: "Windows")
    monkeypatch.setattr(m.subprocess, "Popen", FakePopen)
    res = m.run_argv(["C:\\mf\\condabin\\mamba.bat", "install", "numpy>=2.0,<2.1"], prefix="C:\\mf\\envs\\b")
    assert res.stdout == "out"
    assert seen["kw"]["shell"] is True and seen["args"].endswith('"numpy>=2.0,<2.1"')
    assert seen["kw"]["env"]["PATH"].startswith("C:\\mf\\envs\\b")
    m.run_argv(["C:\\py.exe", "-c", "x"])
    assert isinstance(seen["args"], list) and "shell" not in seen["kw"]


# ─────────────────────────────────────────────────────────────────────────────
# command line and menu
# ─────────────────────────────────────────────────────────────────────────────
def test_parse_args_combinations(m):
    a = m.parse_args(["--dry-run"])
    assert a.dry_run and a.update
    assert m.parse_args(["--update", "--dry-run", "-n", "x"]).name == "x"
    for bad in (["--dry-run", "--reinstall"], ["--dry-run", "--keep-existing"],
                ["--dry-run", "--pytorch-only"], ["--update", "--reinstall"],
                ["--keep-existing", "--pytorch-only"]):
        with pytest.raises(SystemExit):
            m.parse_args(bad)


@pytest.mark.parametrize("answer, choice", [
    ("1", "update"), ("", "update"), (None, "update"), ("x", "update"), ("2", "keep"),
    (" 3 ", "reinstall"), ("4", "cancel")])
def test_existing_env_choice(m, answer, choice):
    assert m.existing_env_choice(answer) == choice


def test_menu_eof_and_ctrl_c(m, monkeypatch):
    def eof(_):
        raise EOFError

    def ctrl_c(_):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.input", eof)
    assert m.ask_existing_env_choice() == "update"
    monkeypatch.setattr("builtins.input", ctrl_c)
    assert m.ask_existing_env_choice() == "cancel"


# ─────────────────────────────────────────────────────────────────────────────
# openmp_check.py command line
# ─────────────────────────────────────────────────────────────────────────────
def test_openmp_check_cli(monkeypatch):
    omp = load_module(OMP_CHECK, "openmp_check")
    with pytest.raises(SystemExit):
        omp.main([])
    with pytest.raises(SystemExit):
        omp.main(["--clash", "--btrack"])
    seen = []
    monkeypatch.setattr(omp, "run_parent", lambda mode, timeout: seen.append((mode, timeout)) or 0)
    assert omp.main(["--single-runtime"]) == 0 and seen == [("single-runtime", omp.DEFAULT_TIMEOUT_S)]
    assert omp._describe_exit(-11).startswith("crashed with signal 11")
    assert omp._describe_exit(None) == "timed out (hang)"


# ─────────────────────────────────────────────────────────────────────────────
# conda names vs Python dist names
# ─────────────────────────────────────────────────────────────────────────────
def _write_meta(prefix, name, version, files):
    meta = Path(prefix) / "conda-meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / f"{name}-{version}-0.json").write_text(json.dumps({"name": name, "version": version,
                                                                "files": files}))


SP = "lib/python3.12/site-packages"


def test_dists_from_files_reads_site_packages_dist_info_only(m):
    files = [f"{SP}/setuptools-84.0.0.dist-info/METADATA",
             f"{SP}/setuptools/_vendor/packaging-24.2.dist-info/METADATA",   # vendored: ignored
             f"{SP}/old_pkg-1.0-py3.12.egg-info", "Lib\\site-packages\\Foo_Bar-2.0.dist-info\\RECORD",
             "lib/libigraph.dylib"]
    assert m.dists_from_files(files) == ("foo-bar", "old-pkg", "setuptools")
    assert m.dists_from_files([]) == () and m.dists_from_files(None) == ()


def test_records_keep_exact_conda_names_and_dists_from_conda_meta(m, tmp_path):
    """Recorded from the real behav3d env: the metapackage / C-library halves have no dist-info."""
    _write_meta(tmp_path, "typing-extensions", "4.16.0", ["info/licenses/LICENSE"])
    _write_meta(tmp_path, "typing_extensions", "4.16.0", [f"{SP}/typing_extensions-4.16.0.dist-info/RECORD",
                                                          f"{SP}/typing_extensions.py"])
    _write_meta(tmp_path, "igraph", "1.0.1", ["lib/libigraph.dylib"])
    _write_meta(tmp_path, "python-igraph", "1.0.0", [f"{SP}/igraph-1.0.0.dist-info/RECORD"])
    _write_meta(tmp_path, "seaborn", "0.13.2", [])
    _write_meta(tmp_path, "seaborn-base", "0.13.2", [f"{SP}/seaborn-0.13.2.dist-info/RECORD"])
    listing = [{"name": n, "version": v, "build_string": "b", "channel": "conda-forge"}
               for n, v in (("typing-extensions", "4.16.0"), ("typing_extensions", "4.16.0"),
                            ("igraph", "1.0.1"), ("python-igraph", "1.0.0"), ("seaborn", "0.13.2"),
                            ("seaborn-base", "0.13.2"))]
    recs = m.records_from_list(listing, m.conda_meta_dists(tmp_path))
    assert set(recs) == {r["name"] for r in listing}            # no collision
    assert recs["typing-extensions"]["dists"] == [] and recs["igraph"]["dists"] == []
    assert recs["python-igraph"]["dists"] == ["igraph"]
    state = {"conda": recs, "dists": {}}
    assert m.record_for_dist(state, "typing-extensions")["name"] == "typing_extensions"
    assert m.record_for_dist(state, "igraph")["name"] == "python-igraph"
    assert m.record_for_dist(state, "seaborn")["name"] == "seaborn-base"
    assert m.find_record(recs, "seaborn")["name"] == "seaborn"   # exact name first
    # yml 'igraph>=0.11' / 'seaborn>=0.13': the record version is checked, not a Python dist
    req = m.build_probe_request({"conda": ["igraph>=0.11", "seaborn>=0.13"], "pip": []}, recs)
    assert not [c for c in req["specs"] if c["key"].startswith("conda:")]
    assert {c["key"] for c in req["versions"]} == {"record:igraph", "record:seaborn"}


@pytest.mark.parametrize("name, dists", [
    ("igraph", ()), ("tzdata", ()), ("brotli", ()), ("seaborn", ()), ("typing-extensions", ()),
    ("prompt_toolkit", ()), ("cached-property", ()), ("libblas", ()), ("libtorch", ()),
    ("_openmp_mutex", ()), ("python", ()), ("python_abi", ()),
    ("typing_extensions", ("typing-extensions",)), ("prompt-toolkit", ("prompt-toolkit",)),
    ("python-igraph", ("igraph", "python-igraph")), ("python-tzdata", ("tzdata", "python-tzdata")),
    ("python-dateutil", ("dateutil", "python-dateutil")), ("pytorch", ("torch",)),
    ("seaborn-base", ("seaborn",)), ("pyqt", ("pyqt5",)),
])
def test_conda_to_dists_for_new_records(m, name, dists):
    assert m.conda_to_dists(name) == dists


def test_c_library_solve_does_not_touch_python_package(m):
    """Linking the igraph C library must not pip-uninstall the Python 'igraph' (python-igraph)."""
    st = good_state(m)
    st["dists"]["igraph"] = [pip_dist("igraph", "0.11.8")]
    st["dists"]["tzdata"] = [pip_dist("tzdata", "2025.2")]
    solve = solve_of([("igraph", "1.0.1"), ("tzdata", "2026c")], [("igraph", "0.10.15"), ("tzdata", "2025b")])
    assert m.uninstall_set(solve, st) == []
    req = m.breaks_request(solve, st, [], deps_of(m))
    assert "igraph" not in req["after"] and "tzdata" not in req["after"]
    assert m.guard_verdict(solve, st, "Darwin", [], {"breaks": []})[0]


def test_opencv_solve_does_not_satisfy_pip_opencv_requirements(m):
    st = good_state(m)
    st["dists"]["opencv-python-headless"] = [pip_dist("opencv-python-headless", "4.10.0")]
    solve = solve_of([("py-opencv", "4.12.0")])
    removal = m.uninstall_set(solve, st)
    assert removal == ["opencv-python-headless"]                 # the cv2 pip copy still goes
    req = m.breaks_request(solve, st, removal, deps_of(m))
    assert req["after"] == {"opencv-python-headless": None}      # removed, not "becomes 4.12.0"
    assert "opencv-python-headless" not in req["replaced"]


def test_installed_record_files_win_over_name_map(m):
    st = good_state(m)
    st["conda"]["python-igraph"] = dict(cf_record("python-igraph", "1.0.0", "b"), dists=["igraph"])
    st["dists"]["igraph"] = [pip_dist("igraph", "0.11.8")]
    solve = solve_of([("python-igraph", "1.0.1")], [("python-igraph", "1.0.0")])
    assert m.uninstall_set(solve, st) == ["igraph"]
    assert m.breaks_request(solve, st, ["igraph"], deps_of(m))["after"] == {"igraph": "1.0.1"}


# ─────────────────────────────────────────────────────────────────────────────
# conda step: fail closed, shared context, cleanup, restore
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("dry_run", [False, True])
def test_requirement_probe_failure_skips_the_step(m, monkeypatch, tmp_path, capsys, dry_run):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE, breaks_probe=False)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    ctx.dry_run = dry_run
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"]) is False
    assert all("--dry-run" in c for c in fake.calls)              # only the solve ran
    assert "requirement check in the environment did not run" in capsys.readouterr().out
    assert ctx.backup_dir is None


def test_success_removes_rollback_wheels_keeps_snapshot(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    snap = ctx.ensure_backup_dir(st) / "snapshot.txt"
    snap.write_text("x")
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"])
    assert any(c[1:4] == ["-m", "pip", "download"] for c in fake.calls)
    assert not (ctx.backup_dir / "wheels").exists() and snap.exists()


def test_torch_action_uses_the_run_context(m, monkeypatch):
    import inspect
    assert list(inspect.signature(m.install_pytorch).parameters) == ["conda_path", "gpu_info", "force_cpu"]
    seen = []
    monkeypatch.setattr(m, "get_platform", lambda: "Darwin")
    monkeypatch.setattr(m, "get_package_manager", lambda: "/r/condabin/mamba")
    monkeypatch.setattr(m, "collect_env_state", lambda *a, **k: {"prefix": "/p"})
    monkeypatch.setattr(m, "conda_action", lambda ctx, *a, **k: seen.append(ctx) or True)
    ctx = m.UpdateContext("/r/condabin/conda", deps_of(m))
    action = m.Action("torch", "PyTorch", ["pytorch", "torchvision"], "pip torch")
    args = m.parse_args(["--update"])
    assert m.run_action(ctx, {}, action, "c", {"recommended": "mps"}, args, False)
    assert seen == [ctx]
    assert m.install_pytorch("c", {"recommended": "mps"}) and seen[1] is not ctx


def test_conda_copy_removed_by_pip_is_restored_after_success(m, monkeypatch, tmp_path):
    """pip removes torchaudio's conda copy first; torchaudio is not in LINK, so it is put back."""
    st = torch_state(m, tmp_path)
    st["dists"]["torchaudio"] = [conda_dist("torchaudio", "2.9.0"), pip_dist("torchaudio", "2.9.0+cpu")]
    st["conda"]["torchaudio"] = cf_record("torchaudio", "2.9.0", "py312_0")
    fake = FakeEnv(m, st["dists"], TORCH_SOLVE)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"])
    real = _index(fake.calls, lambda c: c[1] == "install" and "--dry-run" not in c
                  and "--download-only" not in c and "--force-reinstall" not in c)
    restore = ["/r/condabin/mamba", "install", "-p", str(tmp_path), "-c", "conda-forge", "-y",
               "--force-reinstall", "torchaudio=2.9.0=py312_0"]
    assert fake.calls.index(restore) > real
    # scipy's conda copy was also taken, but scipy is relinked by the solve: not restored
    assert not any(c[-1].startswith("scipy=") and "--force-reinstall" in c and "--download-only" not in c
                   and "--dry-run" not in c for c in fake.calls)


def test_conda_copies_to_restore_rules(m):
    st = good_state(m)
    removed = [("scipy", "1.18.1", "conda"), ("torch", "2.9.0", "pip"), ("numpy", "2.0.2", "conda"),
               ("pandas", "2.3", "conda")]
    now = {"numpy": [conda_dist("numpy", "2.0.2")]}
    # scipy relinked, torch is a pip copy, numpy is back already -> only pandas
    assert m.conda_copies_to_restore(st, removed, {"scipy"}, now) == [("pandas", "2.3", "conda")]
    # pandas only in UNLINK: conda removed it on purpose -> not restored
    assert m.conda_copies_to_restore(st, removed, {"scipy", "pandas"}, now) == []


def test_unlink_only_record_is_not_restored_after_success(m, monkeypatch, tmp_path):
    st = torch_state(m, tmp_path)
    st["dists"]["torchaudio"] = [conda_dist("torchaudio", "2.9.0"), pip_dist("torchaudio", "2.9.0+cpu")]
    st["conda"]["torchaudio"] = cf_record("torchaudio", "2.9.0", "py312_0")
    solve = copy.deepcopy(TORCH_SOLVE)
    solve["actions"]["UNLINK"].append({"name": "torchaudio", "version": "2.9.0", "build_string": "py312_0",
                                       "channel": "conda-forge"})
    fake = FakeEnv(m, st["dists"], solve)
    ctx = setup_fake(m, monkeypatch, tmp_path, fake)
    assert m.conda_action(ctx, st, "torch", ["pytorch", "torchvision"])
    assert not any("--force-reinstall" in c and c[-1].startswith("torchaudio=") and "--download-only" not in c
                   for c in fake.calls)
    assert not ctx.recovery


# ─────────────────────────────────────────────────────────────────────────────
# Windows manager root, env prefix fallback
# ─────────────────────────────────────────────────────────────────────────────
def test_mamba_exe_from_bat_gets_root_prefix(m, monkeypatch, tmp_path):
    (tmp_path / "condabin").mkdir()
    (tmp_path / "Library" / "bin").mkdir(parents=True)
    bat = tmp_path / "condabin" / "mamba.bat"
    bat.write_text("")
    exe = tmp_path / "Library" / "bin" / "mamba.exe"
    exe.write_text("")
    assert m.resolve_manager_exe(str(bat)) == str(exe)
    seen = []

    class FakePopen:
        def __init__(self, args, **kw):
            seen.append(kw["env"])
            self.returncode, self.pid = 0, 1

        def communicate(self, input=None, timeout=None):
            return "", ""
    monkeypatch.setattr(m.subprocess, "Popen", FakePopen)
    monkeypatch.setenv("MAMBA_ROOT_PREFIX", "/elsewhere")
    m.run_argv([str(exe), "env", "list", "--json"])
    m.run_argv(["/usr/bin/other"])
    assert seen[0]["MAMBA_ROOT_PREFIX"] == str(tmp_path)
    assert seen[1]["MAMBA_ROOT_PREFIX"] == "/elsewhere"


def test_env_prefix_falls_back_to_manager_run(m, monkeypatch, tmp_path):
    calls = []

    def fake(argv, **kw):
        calls.append([str(a) for a in argv])
        if argv[1:2] == ["run"]:
            return m.RunResult(0, f"some banner\n{tmp_path}\n", "", False)
        return m.RunResult(1, "not json", "boom", False)          # env list / info fail
    monkeypatch.setattr(m, "run_argv", fake)
    monkeypatch.setattr(m, "get_package_manager", lambda: "/r/condabin/mamba")
    m._MANAGER_INFO.clear()
    assert m.env_prefix("c", "behav3d") == str(tmp_path)
    assert ["/r/condabin/mamba", "run", "-n", "behav3d", "python", "-c",
            "import sys; print(sys.prefix)"] in calls
    monkeypatch.setattr(m, "run_argv", lambda argv, **kw: m.RunResult(1, "", "", False))
    assert m.env_prefix("c", "behav3d") is None


# ─────────────────────────────────────────────────────────────────────────────
# verify: plugin check with --skip-behav3d, shadow notice after a fresh install
# ─────────────────────────────────────────────────────────────────────────────
def test_verify_plugin_soft_with_skip_behav3d_and_fresh_install_shadow_info(m, monkeypatch, tmp_path, capsys):
    st = copy.deepcopy(state_from_fixtures(m))        # numpy/scipy shadowed by pip copies
    st["dists"]["torch"] = [conda_dist("torch", "2.15.0")]
    st["omp"] = {"lib_dir": "<PREFIX>/lib", "torch": [], "cvxopt": [], "prefix_lib": []}
    _verify_with(m, monkeypatch, tmp_path, st)       # installs the fakes
    plain = m.run_argv

    def fake(argv, **kw):
        if "behav3d.napari" in str(argv[-1]):
            return m.RunResult(1, "", "ImportError", False)
        return plain(argv, **kw)
    monkeypatch.setattr(m, "run_argv", fake)
    assert m.verify_environment("c")["hard_failures"] == ["BEHAV3D Plugin cannot be imported"]
    res = m.verify_environment("c", skip_behav3d=True)
    assert res["hard_failures"] == [] and any("shadowed" in w for w in res["warnings"])
    capsys.readouterr()
    res = m.verify_environment("c", skip_behav3d=True, update_mode=False)
    out = capsys.readouterr().out
    assert not any("shadowed" in w for w in res["warnings"])
    assert "[INFO]" in out and "expected after a fresh install" in out


# ─────────────────────────────────────────────────────────────────────────────
# main(): refused update, launcher config, dry-run exit code, line buffering
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("existing, update_mode, set_launcher, action", [
    (None, True, False, "write"),
    ({"env_name": "behav3d"}, True, False, "write"),
    ({"env_name": "behav3d_updtest"}, True, False, "keep"),
    ({"env_name": "behav3d_updtest"}, True, True, "write"),
    ({"env_name": "behav3d_updtest"}, False, False, "write"),     # full install: always
    ({}, True, False, "write"),
])
def test_launcher_config_action(m, existing, update_mode, set_launcher, action):
    assert m.launcher_config_action(existing, "behav3d", update_mode, set_launcher) == action


def _main_fakes(m, monkeypatch, argv, run_update_result, config=None):
    called = []
    monkeypatch.setattr(m.sys, "argv", ["install_behav3d.py"] + argv)
    monkeypatch.setattr(m, "get_gpu_info", lambda: {"recommended": "mps", "nvidia_gpu": False,
                                                    "apple_silicon": True})
    monkeypatch.setattr(m, "find_conda", lambda: "/r/condabin/conda")
    monkeypatch.setattr(m, "check_windows_long_paths", lambda: True)
    monkeypatch.setattr(m, "check_env_exists", lambda c, n: True)
    monkeypatch.setattr(m, "run_update", lambda *a: run_update_result)
    monkeypatch.setattr(m, "read_env_config", lambda path=None: config)
    for name in ("fix_freetype_windows", "fix_icu_for_pyqt6_windows", "save_env_config", "launch_napari"):
        monkeypatch.setattr(m, name, lambda *a, _n=name, **k: called.append(_n))
    monkeypatch.setattr(m, "verify_environment",
                        lambda *a, **k: called.append("verify") or {"ok": True, "hard_failures": [], "warnings": []})
    monkeypatch.setattr("builtins.input", lambda *_: called.append("input") or "2")
    return called


def test_main_stops_when_update_did_not_run(m, monkeypatch):
    called = _main_fakes(m, monkeypatch, ["--update"], (1, False))
    assert m.main() == 1 and called == []


def test_main_update_keeps_launcher_of_other_env(m, monkeypatch, capsys):
    called = _main_fakes(m, monkeypatch, ["--update", "-n", "behav3d_updtest"], (0, True),
                         config={"pkg_manager": "/r/condabin/mamba", "env_name": "behav3d"})
    assert m.main() == 0
    assert "save_env_config" not in called and "input" not in called and "verify" in called
    assert "still uses environment 'behav3d'" in capsys.readouterr().out
    called = _main_fakes(m, monkeypatch, ["--update", "-n", "behav3d_updtest", "--set-launcher"], (0, True),
                         config={"pkg_manager": "/r/condabin/mamba", "env_name": "behav3d"})
    assert m.main() == 0 and "save_env_config" in called


def test_main_dry_run_never_writes(m, monkeypatch):
    called = _main_fakes(m, monkeypatch, ["--dry-run", "--set-launcher"], (2, False), config=None)
    assert m.main() == 2 and called == []


def test_dry_run_exit_code_2_when_a_conda_step_would_be_skipped(m, monkeypatch, tmp_path):
    st = good_state(m)
    st["conda"].pop("nomkl")                       # plan: one extras step
    monkeypatch.setattr(m, "collect_env_state", lambda *a, **k: st)
    monkeypatch.setattr(m, "get_platform", lambda: "Darwin")
    monkeypatch.setattr(m, "get_package_manager", lambda: "/r/condabin/mamba")
    monkeypatch.setattr(m, "find_project_root", lambda: Path(PROJECT))
    args = m.parse_args(["--dry-run"])
    monkeypatch.setattr(m, "conda_action", lambda *a, **k: False)
    assert m.run_update("c", {"recommended": "mps"}, args) == (2, False)
    monkeypatch.setattr(m, "conda_action", lambda *a, **k: True)
    assert m.run_update("c", {"recommended": "mps"}, args) == (0, False)


def test_line_buffer_output_tolerates_odd_streams(m):
    class NoReconf:
        pass

    class Refuses:
        def reconfigure(self, **kw):
            raise ValueError("detached")

    class Ok:
        def reconfigure(self, **kw):
            self.kw = kw
    ok = Ok()
    m.line_buffer_output([NoReconf(), Refuses(), ok])
    assert ok.kw == {"line_buffering": True}


def test_set_launcher_flag_parses(m):
    assert m.parse_args(["--update", "--set-launcher"]).set_launcher
    assert m.parse_args(["--dry-run", "--set-launcher"]).dry_run
