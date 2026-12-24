#!/usr/bin/env python3
"""
BEHAV3D Installer Script
========================

This script handles the complete installation of BEHAV3D, including:
1. Installing Micromamba if conda is not found (lightweight conda alternative)
2. Detecting CUDA/GPU availability
3. Creating the conda environment with appropriate PyTorch version
4. Installing Cellpose with or without GPU support

Usage:
    python install_behav3d.py              # Full installation (default env: behav3d)
    python install_behav3d.py -n myenv     # Install with custom environment name
    python install_behav3d.py --update     # Update an existing env: only what is missing/outdated
    python install_behav3d.py --dry-run    # Show what --update would do; change nothing
    python install_behav3d.py --cpu-only   # Force CPU-only installation
    python install_behav3d.py --pytorch-only  # Only install PyTorch/Cellpose (env exists)
    python install_behav3d.py --check      # Check system info only

PyTorch comes from conda-forge on macOS and Linux, so torch, scikit-learn and numba share the
environment's single OpenMP runtime (llvm-openmp). A pip torch wheel bundles its own libomp, and
two OpenMP runtimes in one process crash or hang. Windows keeps the pip wheel (conda-forge's
Windows torch needs MKL, which this installer's nomkl/OpenBLAS setup excludes).

Cross-platform: Windows, macOS, Linux

This file is standard library only at module level and stays Python 3.8 compatible: it runs under
the system or Miniforge-base Python, and SmartMicroscopy's installer loads it as a module.
Version comparisons happen inside the target environment's Python (PROBE_CODE below).
"""
from __future__ import annotations

import subprocess
import sys
import os
import platform
import re
import shlex
import shutil
import signal
import tempfile
import time
import urllib.request
import argparse
import json
from collections import namedtuple
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================

DEFAULT_ENV_NAME = "behav3d"
PYTHON_VERSION = "3.12"
CUDA_VERSION = "cu128"  # Default CUDA version for PyTorch

# Global variable that will be set from command line args
ENV_NAME = DEFAULT_ENV_NAME

# Set by check_windows_long_paths(): when True, package operations use conda instead
# of mamba to keep package-cache paths under Windows' 260-character limit.
PREFER_CONDA = False

INSTALL_DIR = Path(__file__).resolve().parent
ENV_FILE = INSTALL_DIR / "environment.yml"
OPENMP_CHECK = INSTALL_DIR / "openmp_check.py"

CELLPOSE_REQ = "cellpose==3.1.1.2"
CELLPOSE_INSTALL = "cellpose[gui]==3.1.1.2"
CONVPAINT_REQ = "napari-convpaint"
TORCH_FAMILY = ("torch", "torchvision", "torchaudio")
PYTORCH_INDEX = "https://download.pytorch.org/whl/"

# conda package name -> Python distribution name(s). Only for records whose file list is not known
# (packages a solve would newly link): an installed record's Python dists come from the
# *.dist-info folders in its conda-meta file list (record_dists). By name: the table below, then
# CONDA_NO_PYTHON / lib* / _* -> none, python-X -> X and python-X, else the conda name itself.
CONDA_TO_DIST = {
    "pytorch": ("torch",),
    "matplotlib-base": ("matplotlib",),
    "dask-core": ("dask",),
    "msgpack-python": ("msgpack",),
    "pytables": ("tables",),
    "seaborn-base": ("seaborn",),
    "pyqt": ("PyQt5",),          # conda-forge pyqt is PyQt5 (PyQt5-*.dist-info)
    "py-opencv": ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
                  "opencv-contrib-python-headless"),
    "opencv": ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
               "opencv-contrib-python-headless"),
}
# Exact conda names that are C libraries, data or metapackages, not the Python package of the same
# (normalised) name: igraph (C library; Python: python-igraph), tzdata (data; python-tzdata),
# brotli (C library; brotli-python), seaborn / matplotlib / dask (metapackages), and the
# empty alias metapackages typing-extensions, prompt_toolkit, cached-property.
CONDA_NO_PYTHON = frozenset({
    "igraph", "tzdata", "brotli", "seaborn", "matplotlib", "dask", "typing-extensions",
    "prompt_toolkit", "cached-property", "python", "python_abi", "python-abi3", "python-gil",
})
# A py-opencv solve must not count as providing opencv-python(-headless) in the requirement check:
# those names map only for removing pip copies of cv2.
NO_REQUIREMENT_MAP = frozenset({"py-opencv", "opencv"})

# Variables that hide (or paper over) a two-OpenMP-runtime clash; removed for the dynamic check.
OMP_HIDING_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "KMP_DUPLICATE_LIB_OK")
OPENMP_CHECK_TIMEOUT_S = 180

# Neutral wording (also shown when SmartMicroscopy's installer runs these steps).
UPDATE_HINT = "update this environment with your installer's update option"

# Miniforge download URLs (more reliable than Miniconda for conda-forge)
MINIFORGE_URLS = {
    "Windows": "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe",
    "Darwin": "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-{arch}.sh",
    "Linux": "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh",
}

# Micromamba download URLs (lightweight, standalone conda alternative)
MICROMAMBA_URLS = {
    "Windows": "https://micro.mamba.pm/api/micromamba/win-64/latest",
    "Darwin": "https://micro.mamba.pm/api/micromamba/osx-{arch}/latest",
    "Linux": "https://micro.mamba.pm/api/micromamba/linux-64/latest",
}

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

class Colors:
    """ANSI color codes for terminal output"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_header(text):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text:^60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}\n")

def print_step(text):
    print(f"{Colors.CYAN}[STEP]{Colors.ENDC} {text}")

def print_success(text):
    print(f"{Colors.GREEN}[SUCCESS]{Colors.ENDC} {text}")

def print_warning(text):
    print(f"{Colors.WARNING}[WARNING]{Colors.ENDC} {text}")

def print_error(text):
    print(f"{Colors.FAIL}[ERROR]{Colors.ENDC} {text}")

def print_info(text):
    print(f"{Colors.BLUE}[INFO]{Colors.ENDC} {text}")

def get_platform():
    """Get the current platform."""
    return platform.system()

def get_architecture():
    """Get CPU architecture."""
    machine = platform.machine().lower()
    if machine in ('arm64', 'aarch64'):
        return 'arm64'
    return 'x86_64'

def run_command(cmd, shell=True, capture=False, check=True):
    """Run a shell command."""
    try:
        if capture:
            result = subprocess.run(cmd, shell=shell, capture_output=True, text=True, check=check)
            return result.stdout.strip()
        else:
            subprocess.run(cmd, shell=shell, check=check)
            return True
    except subprocess.CalledProcessError as e:
        if capture:
            return None
        raise e


RunResult = namedtuple("RunResult", "returncode stdout stderr timed_out")

# mamba.exe path -> its installation root, for executables resolve_manager_exe() found behind a
# condabin\mamba.bat wrapper (which sets MAMBA_ROOT_PREFIX before starting mamba.exe).
_MAMBA_EXE_ROOTS = {}

# A .bat/.cmd manager must go through cmd.exe. Every argument is put in double quotes, where
# cmd.exe treats <>|&^ as text; '"' and '%' cannot be quoted safely, so they are refused.
CMD_UNSAFE_CHARS = '"%'


def is_batch_file(path):
    return str(path).lower().endswith((".bat", ".cmd"))


def cmd_quote_argv(argv):
    """Build the cmd.exe string for a .bat/.cmd manager: every argument double-quoted."""
    for arg in argv:
        bad = [c for c in CMD_UNSAFE_CHARS if c in str(arg)]
        if bad:
            raise ValueError(f"Argument {arg!r} contains {''.join(bad)!r}, which cannot be passed "
                             "safely through a .bat/.cmd package manager")
    return " ".join(f'"{arg}"' for arg in argv)


def windows_path_entries(prefix):
    """PATH entries that `conda activate` adds on Windows (DLL lookup for the env's Python)."""
    p = Path(prefix)
    return [str(p), str(p / "Library" / "mingw-w64" / "bin"), str(p / "Library" / "usr" / "bin"),
            str(p / "Library" / "bin"), str(p / "Scripts")]


def _kill_process_tree(proc):
    if get_platform() == "Windows":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()


def run_argv(argv, check=False, capture=True, env=None, timeout=None, input_text=None,
             prefix=None, cwd=None):
    """Run a command given as an argument list, without a shell.

    capture=False streams the output to the terminal (long installs). With a timeout the child
    gets its own process group / session, which is killed as a whole on timeout. On Windows,
    `prefix` adds the environment's activation PATH entries. A .bat/.cmd first argument is run
    through cmd.exe with every argument double-quoted (see cmd_quote_argv).
    Returns RunResult(returncode, stdout, stderr, timed_out); check=True raises on failure.
    """
    argv = [str(a) for a in argv]
    windows = get_platform() == "Windows"
    run_env = dict(os.environ if env is None else env)
    root = _MAMBA_EXE_ROOTS.get(argv[0]) if argv else None
    if root:   # mamba.exe resolved from condabin\mamba.bat: set what the .bat would set
        run_env["MAMBA_ROOT_PREFIX"] = root
    if windows and prefix:
        run_env["PATH"] = os.pathsep.join(windows_path_entries(prefix) + [run_env.get("PATH", "")])
    kwargs = {"env": run_env, "cwd": cwd, "text": True, "errors": "replace"}
    if capture:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    if input_text is not None:
        kwargs["stdin"] = subprocess.PIPE
    if timeout is not None:   # own group, so the whole tree can be killed (Ctrl-C stays normal otherwise)
        if windows:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["start_new_session"] = True
    if windows and is_batch_file(argv[0]):
        proc = subprocess.Popen(cmd_quote_argv(argv), shell=True, **kwargs)
    else:
        proc = subprocess.Popen(argv, **kwargs)
    try:
        out, err = proc.communicate(input=input_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        out, err = proc.communicate()
        if check:
            raise
        return RunResult(None, out or "", err or "", True)
    except KeyboardInterrupt:
        proc.kill()
        raise
    result = RunResult(proc.returncode, out or "", err or "", False)
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, argv, result.stdout, result.stderr)
    return result


def show_argv(argv):
    """Printable form of an argument list (for 'Running:' lines and recovery hints)."""
    return " ".join(shlex.quote(str(a)) for a in argv)


def _load_json(text):
    """JSON from a manager's stdout, tolerating banner lines before the document."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    for opener in ("{", "["):
        idx = text.find(opener)
        if idx >= 0:
            try:
                return json.loads(text[idx:])
            except ValueError:
                continue
    return None

# =============================================================================
# CONDA DETECTION & INSTALLATION
# =============================================================================

def find_conda():
    """Find conda-compatible package manager (prefers mamba > micromamba > conda)."""
    # Check PATH - prefer mamba (faster) over conda
    conda_names = ['mamba', 'micromamba', 'conda']
    
    for name in conda_names:
        path = shutil.which(name)
        if path:
            return path
    
    # Check common installation paths (mamba/miniforge first, then conda)
    home = Path.home()
    common_paths = [
        # Miniforge/Mambaforge include mamba by default
        home / "miniforge3" / "condabin" / "mamba",
        home / "mambaforge" / "condabin" / "mamba",
        # Micromamba
        home / "micromamba" / "micromamba",
        home / "micromamba" / "bin" / "micromamba",
        # Fall back to conda
        home / "miniforge3" / "condabin" / "conda",
        home / "mambaforge" / "condabin" / "conda",
        home / "miniconda3" / "condabin" / "conda",
        home / "anaconda3" / "condabin" / "conda",
        # Windows-specific paths (mamba first, then conda)
        Path("C:/Users") / os.environ.get("USERNAME", "") / "miniforge3" / "condabin" / "mamba.bat",
        Path("C:/Users") / os.environ.get("USERNAME", "") / "mambaforge" / "condabin" / "mamba.bat",
        Path("C:/Users") / os.environ.get("USERNAME", "") / "micromamba" / "micromamba.exe",
        Path("C:/Users") / os.environ.get("USERNAME", "") / "miniforge3" / "condabin" / "conda.bat",
        Path("C:/Users") / os.environ.get("USERNAME", "") / "miniconda3" / "condabin" / "conda.bat",
        Path("C:/ProgramData/miniforge3/condabin/mamba.bat"),
        Path("C:/ProgramData/miniforge3/condabin/conda.bat"),
        Path("C:/ProgramData/miniconda3/condabin/conda.bat"),
    ]
    
    for p in common_paths:
        if p.exists():
            return str(p)
    
    return None

def install_miniforge():
    """Download and install Miniforge."""
    print_step("Installing Miniforge (conda-forge distribution)...")
    
    system = get_platform()
    arch = get_architecture()
    
    if system == "Darwin":
        url = MINIFORGE_URLS[system].format(arch=arch)
    else:
        url = MINIFORGE_URLS[system]
    
    # Download installer
    print_info(f"Downloading from: {url}")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        if system == "Windows":
            installer_path = Path(tmpdir) / "miniforge_installer.exe"
        else:
            installer_path = Path(tmpdir) / "miniforge_installer.sh"
        
        urllib.request.urlretrieve(url, installer_path)
        print_success("Download complete")
        
        # Install
        install_path = Path.home() / "miniforge3"
        
        if system == "Windows":
            print_step("Running installer (this may take a few minutes)...")
            cmd = f'start /wait "" "{installer_path}" /InstallationType=JustMe /RegisterPython=0 /S /D={install_path}'
            run_command(cmd)
        else:
            print_step("Running installer...")
            os.chmod(installer_path, 0o755)
            cmd = f'bash "{installer_path}" -b -p "{install_path}"'
            run_command(cmd)
        
        # Initialize conda
        conda_path = install_path / "condabin" / ("conda.bat" if system == "Windows" else "conda")
        
        if conda_path.exists():
            print_success(f"Miniforge installed at: {install_path}")
            
            # Initialize shell
            print_step("Initializing conda for your shell...")
            if system == "Windows":
                run_command(f'"{conda_path}" init cmd.exe powershell', check=False)
            else:
                run_command(f'"{conda_path}" init bash zsh', check=False)
            
            return str(conda_path)
        else:
            print_error("Installation failed - conda not found after install")
            return None

def install_micromamba():
    """Download and install Micromamba (lightweight conda alternative)."""
    print_step("Installing Micromamba (lightweight conda alternative)...")
    
    system = get_platform()
    arch = get_architecture()
    
    if system == "Darwin":
        url = MICROMAMBA_URLS[system].format(arch=arch)
    else:
        url = MICROMAMBA_URLS[system]
    
    # Download micromamba
    print_info(f"Downloading from: {url}")
    
    install_path = Path.home() / "micromamba"
    install_path.mkdir(exist_ok=True)
    
    if system == "Windows":
        micromamba_exe = install_path / "micromamba.exe"
    else:
        micromamba_exe = install_path / "bin" / "micromamba"
        (install_path / "bin").mkdir(exist_ok=True)
    
    try:
        urllib.request.urlretrieve(url, micromamba_exe)
        
        if system != "Windows":
            os.chmod(micromamba_exe, 0o755)
        
        print_success(f"Micromamba installed at: {micromamba_exe}")
        
        # Initialize micromamba
        print_step("Initializing micromamba...")
        
        # Set the root prefix
        root_prefix = install_path / "envs"
        root_prefix.mkdir(exist_ok=True)
        
        if system == "Windows":
            # Set environment variables for Windows
            run_command(f'setx MAMBA_ROOT_PREFIX "{root_prefix}"', check=False)
            run_command(f'"{micromamba_exe}" shell init -s powershell -p "{root_prefix}"', check=False)
        else:
            # Initialize for bash/zsh
            run_command(f'"{micromamba_exe}" shell init -s bash -p "{root_prefix}"', check=False)
            run_command(f'"{micromamba_exe}" shell init -s zsh -p "{root_prefix}"', check=False)
        
        print_success("Micromamba initialized")
        return str(micromamba_exe)
        
    except Exception as e:
        print_error(f"Failed to install micromamba: {e}")
        return None

# =============================================================================
# GPU/CUDA DETECTION
# =============================================================================

def check_nvidia_gpu():
    """Check if NVIDIA GPU is available."""
    system = get_platform()
    
    # Try nvidia-smi
    try:
        if system == "Windows":
            result = run_command("nvidia-smi", capture=True, check=False)
        else:
            result = run_command("nvidia-smi", capture=True, check=False)
        
        if result and "NVIDIA" in result:
            # Extract GPU name
            lines = result.split('\n')
            for line in lines:
                if "NVIDIA" in line and "Driver" not in line:
                    gpu_name = line.strip()
                    return True, gpu_name
            return True, "NVIDIA GPU detected"
    except:
        pass
    
    return False, None

def parse_cuda_driver_version(nvidia_smi_output):
    """'CUDA Version: 12.8' in nvidia-smi's header -> '12.8' (None if absent)."""
    match = re.search(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)?)", nvidia_smi_output or "")
    return match.group(1) if match else None


def nvidia_driver_cuda_version():
    """Highest CUDA version the installed NVIDIA driver supports, from nvidia-smi."""
    try:
        return parse_cuda_driver_version(run_argv(["nvidia-smi"], timeout=60).stdout)
    except (OSError, ValueError):
        return None

def check_cuda_available():
    """Check if CUDA is available via PyTorch (if installed)."""
    try:
        result = run_command(
            f'python -c "import torch; print(torch.cuda.is_available())"',
            capture=True, check=False
        )
        return result == "True"
    except:
        return False

def check_apple_silicon():
    """Check if running on Apple Silicon (M1/M2/M3)."""
    if get_platform() == "Darwin" and get_architecture() == "arm64":
        return True
    return False

def get_gpu_info():
    """Get comprehensive GPU information."""
    info = {
        "platform": get_platform(),
        "architecture": get_architecture(),
        "nvidia_gpu": False,
        "nvidia_gpu_name": None,
        "apple_silicon": False,
        "cuda_available": False,
        "recommended": "cpu"
    }
    
    # Check NVIDIA
    has_nvidia, gpu_name = check_nvidia_gpu()
    info["nvidia_gpu"] = has_nvidia
    info["nvidia_gpu_name"] = gpu_name
    info["cuda_driver_version"] = nvidia_driver_cuda_version() if has_nvidia else None

    # Check Apple Silicon
    info["apple_silicon"] = check_apple_silicon()
    
    # Determine recommendation
    if has_nvidia:
        info["recommended"] = "cuda"
    elif info["apple_silicon"]:
        info["recommended"] = "mps"  # Metal Performance Shaders
    else:
        info["recommended"] = "cpu"
    
    return info

# =============================================================================
# WINDOWS LONG PATH SUPPORT
# =============================================================================

LONG_PATHS_REG_KEY = r"SYSTEM\CurrentControlSet\Control\FileSystem"

def windows_long_paths_enabled():
    """Return True if Windows long path support (LongPathsEnabled=1) is on."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, LONG_PATHS_REG_KEY) as key:
            value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
        return value == 1
    except OSError:
        return False  # value absent = Windows default (disabled)

def enable_windows_long_paths():
    """Set LongPathsEnabled=1 through an elevated reg.exe (Windows shows a UAC prompt)."""
    reg_args = f"add HKLM\\{LONG_PATHS_REG_KEY} /v LongPathsEnabled /t REG_DWORD /d 1 /f"
    ps_cmd = f"Start-Process -FilePath reg.exe -ArgumentList '{reg_args}' -Verb RunAs -Wait -WindowStyle Hidden"
    # Declining the UAC prompt makes Start-Process fail; the re-read below reports it.
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=False)
    return windows_long_paths_enabled()

def check_windows_long_paths():
    """Make sure package extraction won't hit Windows' 260-character path limit.

    mamba 2.x unpacks packages into a per-channel cache folder
    (pkgs\\https\\conda.anaconda.org\\conda-forge\\noarch\\...), which adds ~44 characters
    to every path. With long paths disabled (the Windows default), packages with deep
    file trees (jupyterlab, debugpy, referencing) fail with "extraction failed" /
    "remove_all: The directory is not empty". conda keeps the flat pkgs\\ layout, so it
    is the fallback when long paths cannot be enabled. No-op on macOS/Linux.
    """
    global PREFER_CONDA

    if get_platform() != "Windows":
        return True

    print_header("WINDOWS LONG PATH SUPPORT")
    if windows_long_paths_enabled():
        print_success("Windows long path support is enabled")
        return True

    print_warning("Windows long path support is disabled (Windows default).")
    print_info("Some packages contain file paths longer than Windows' 260-character limit")
    print_info("once unpacked into mamba's package cache, which makes the installation fail.")
    print()
    print("Options:")
    print("  [1] Enable long path support now (recommended; asks for administrator permission)")
    print("  [2] Continue without it (uses conda instead of mamba; slower, but avoids long paths)")
    print("  [3] Cancel installation")
    print()
    try:
        response = input("Choose an option [1/2/3] (default 1): ").strip() or "1"
    except (EOFError, KeyboardInterrupt):
        response = "2"

    if response == "3":
        print_info("Installation cancelled by user.")
        return False

    if response == "1":
        print_step("Enabling Windows long path support (accept the administrator prompt)...")
        if enable_windows_long_paths():
            print_success("Windows long path support enabled")
            return True
        print_warning("Could not enable long path support (permission denied or prompt declined).")
    elif response != "2":
        print_warning(f"Invalid option '{response}'. Continuing without long path support.")

    conda_exe = find_conda_executable()
    if conda_exe:
        PREFER_CONDA = True
        print_info(f"Using conda for package operations: {conda_exe}")
    else:
        print_warning("conda not found; continuing with the current package manager.")
        print_info("If extraction fails, enable long paths (as administrator) with:")
        print_info(f'  reg add "HKLM\\{LONG_PATHS_REG_KEY}" /v LongPathsEnabled /t REG_DWORD /d 1 /f')
    return True

# =============================================================================
# ENVIRONMENT CREATION
# =============================================================================

def find_conda_executable():
    """Find conda itself (not mamba/micromamba), e.g. the conda.bat next to Miniforge's mamba.bat."""
    path = shutil.which("conda")
    if path:
        return path
    conda_name = "conda.bat" if get_platform() == "Windows" else "conda"
    mamba_path = shutil.which("mamba") or find_conda()
    if mamba_path and Path(mamba_path).stem.lower() == "mamba":
        sibling = Path(mamba_path).with_name(conda_name)
        if sibling.exists():
            return str(sibling)
    for base in ("miniforge3", "mambaforge", "miniconda3", "anaconda3"):
        candidate = Path.home() / base / "condabin" / conda_name
        if candidate.exists():
            return str(candidate)
    return None

def get_package_manager():
    """Get the best available package manager (prefers mamba > micromamba > conda)."""
    # Long paths disabled on Windows: use conda (see check_windows_long_paths)
    if PREFER_CONDA:
        conda_exe = find_conda_executable()
        if conda_exe:
            return conda_exe

    # Check for mamba first (fastest)
    mamba_path = shutil.which("mamba")
    if mamba_path:
        return mamba_path
    
    # Check for micromamba
    micromamba_path = shutil.which("micromamba")
    if micromamba_path:
        return micromamba_path
    
    # Fall back to conda
    conda_path = find_conda()
    return conda_path if conda_path else None

def resolve_manager_exe(path):
    """Map a Windows .bat/.cmd manager wrapper to the real executable, when it exists.

    <root>\\condabin\\mamba.bat -> <root>\\Library\\bin\\mamba.exe, conda.bat -> <root>\\Scripts\\conda.exe,
    micromamba stays micromamba.exe. Anything else (and POSIX paths) is returned unchanged; a
    remaining .bat/.cmd is run through cmd.exe with quoted arguments (run_argv). A mamba.exe found
    this way is remembered with its root, so run_argv sets MAMBA_ROOT_PREFIX for its calls.
    """
    if not path:
        return path
    p = Path(path)
    if not is_batch_file(p):
        return str(p)
    root = p.parent.parent if p.parent.name.lower() in ("condabin", "scripts") else p.parent
    candidates = {
        "mamba": [root / "Library" / "bin" / "mamba.exe", root / "Scripts" / "mamba.exe"],
        "conda": [root / "Scripts" / "conda.exe"],
        "micromamba": [p.with_suffix(".exe")],
    }.get(p.stem.lower(), [])
    for candidate in candidates:
        if candidate.exists():
            if p.stem.lower() == "mamba":
                _MAMBA_EXE_ROOTS[str(candidate)] = str(root)
            return str(candidate)
    return str(p)


def manager_exe(conda_path):
    """The package manager used for update/torch steps, as a directly runnable executable."""
    return resolve_manager_exe(get_package_manager() or conda_path)


_MANAGER_INFO = {}


def manager_info(mgr):
    """Root prefix and envs dirs from `<mgr> info --json` (cached per manager).

    conda reports `root_prefix` / `envs_dirs`; mamba 2 and micromamba report
    `base environment` / `envs directories`.
    """
    if mgr in _MANAGER_INFO:
        return _MANAGER_INFO[mgr]
    info = {"root_prefix": None, "envs_dirs": []}
    try:
        data = _load_json(run_argv([mgr, "info", "--json"], timeout=120).stdout)
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        info["root_prefix"] = data.get("root_prefix") or data.get("base environment")
        info["envs_dirs"] = list(data.get("envs_dirs") or data.get("envs directories") or [])
    _MANAGER_INFO[mgr] = info
    return info


def env_list(mgr):
    """Environment prefixes from `<mgr> env list --json`, or None if that did not work."""
    try:
        data = _load_json(run_argv([mgr, "env", "list", "--json"], timeout=120).stdout)
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("envs"), list):
        return [str(e) for e in data["envs"]]
    return None


def _same_path(a, b):
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def pick_env_prefix(envs, name, root_prefix):
    """Pure part of env_prefix(): returns (prefix or None, warning or None)."""
    if name == "base":
        return (root_prefix or (envs[0] if envs else None)), None
    if get_platform() == "Windows":
        matches = [e for e in envs if Path(e).name.lower() == name.lower()]
    else:
        matches = [e for e in envs if Path(e).name == name]
    if not matches:
        return None, None
    preferred = [m for m in matches
                 if root_prefix and _same_path(Path(m).parent, Path(root_prefix) / "envs")]
    chosen = (preferred or matches)[0]
    warning = None
    if len(matches) > 1:
        warning = (f"Several environments are named '{name}': {', '.join(matches)}. "
                   f"Using {chosen}.")
    return chosen, warning


def env_prefix(conda_path, env_name=None):
    """Prefix of the environment (ENV_NAME read at call time when env_name is None), or None."""
    name = ENV_NAME if env_name is None else env_name
    mgr = manager_exe(conda_path)
    envs = env_list(mgr)
    prefix = None
    if envs is not None:
        prefix, warning = pick_env_prefix(envs, name, manager_info(mgr).get("root_prefix"))
        if warning:
            print_warning(warning)
    if prefix is None:
        prefix = env_prefix_via_run(mgr, name)
        if prefix and envs is None:
            print_info(f"The environment list could not be read; found '{name}' at {prefix}.")
    return prefix


def env_prefix_via_run(mgr, name):
    """Fallback for env_prefix(): `<mgr> run -n NAME python -c ...` prints sys.prefix. Or None."""
    try:
        res = run_argv([mgr, "run", "-n", name, "python", "-c", "import sys; print(sys.prefix)"],
                       timeout=300)
    except (OSError, ValueError):
        return None
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if res.returncode != 0 or not lines or not Path(lines[-1]).is_dir():
        return None
    return lines[-1]


def python_in_prefix(prefix):
    if get_platform() == "Windows":
        return str(Path(prefix) / "python.exe")
    return str(Path(prefix) / "bin" / "python")


def env_python(conda_path, env_name=None):
    """The environment's Python executable (derived from its prefix), or None."""
    prefix = env_prefix(conda_path, env_name)
    if not prefix:
        return None
    py = python_in_prefix(prefix)
    return py if Path(py).exists() else None


def check_env_exists(conda_path, env_name):
    """Check if conda environment exists (exact name match, not substring)."""
    try:
        mgr = manager_exe(conda_path)
        envs = env_list(mgr)
        if envs is not None:
            prefix, _ = pick_env_prefix(envs, env_name, manager_info(mgr).get("root_prefix"))
            return prefix is not None
    except Exception:
        pass
    try:
        # Fallback: the plain-text listing
        pkg_mgr = get_package_manager()
        if not pkg_mgr:
            pkg_mgr = conda_path
        result = run_command(f'"{pkg_mgr}" env list', capture=True)
        if not result:
            return False
        # Only match the name column: a substring test would report e.g.
        # 'behav3d_napari_test' as if 'behav3d' existed.
        for line in result.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            # Nameless (--prefix) envs list only a path; those aren't
            # addressable with -n, so skip them.
            if len(parts) >= 2 and parts[0] == env_name:
                return True
        return False
    except:
        return False

def create_conda_environment(conda_path, env_file="environment.yml"):
    """Create the conda environment from yml file."""
    print_step(f"Creating conda environment '{ENV_NAME}'...")
    
    script_dir = Path(__file__).parent
    env_path = script_dir / env_file
    
    if not env_path.exists():
        print_error(f"Environment file not found: {env_path}")
        return False
    
    try:
        # Use best available package manager
        pkg_mgr = get_package_manager()
        if not pkg_mgr:
            pkg_mgr = conda_path
        
        installer_name = Path(pkg_mgr).stem
        print_info(f"Using {installer_name} for environment creation")
        
        # Clean package cache first to avoid SafetyError from corrupted downloads
        print_info("Cleaning package cache to avoid corrupted-package errors...")
        run_command(f'"{pkg_mgr}" clean --packages --tarballs -y', check=False)
        
        # Set conda config to tolerate ClobberError / SafetyError from broken
        # upstream builds (e.g. scikit-image 0.26.0 bundling duplicate .pyc files).
        # These are environment-variable overrides so they don't persist.
        env_overrides = os.environ.copy()
        env_overrides["CONDA_SAFETY_CHECKS"] = "warn"        # downgrade SafetyError to warning
        env_overrides["CONDA_PATH_CONFLICT"]  = "warn"       # downgrade ClobberError to warning
        
        # Use -n flag to override the name in the YAML file
        cmd = f'"{pkg_mgr}" env create -f "{env_path}" -n {ENV_NAME} -y'
        print_info(f"Running: {cmd}")
        subprocess.run(cmd, shell=True, check=True, env=env_overrides)
        print_success(f"Environment '{ENV_NAME}' created successfully")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"Failed to create environment: {e}")
        return False

def get_conda_run_prefix(conda_path, env_name):
    """Get the command prefix to run commands in conda environment."""
    # Use best available package manager
    pkg_mgr = get_package_manager()
    if not pkg_mgr:
        pkg_mgr = conda_path
    return f'"{pkg_mgr}" run -n {env_name}'

# =============================================================================
# ENVIRONMENT STATE (probe run by the environment's own Python)
# =============================================================================

# Run by the env's Python (`python -c PROBE_CODE`), request as JSON on stdin, result as one JSON
# line on stdout. Read-only. Uses packaging, or pip's vendored copy, like SmartMicroscopy's check.
PROBE_CODE = r'''
import json, os, sys, sysconfig
from importlib import metadata
try:
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.specifiers import SpecifierSet
    from pip._vendor.packaging.utils import canonicalize_name

OMP_PREFIXES = ("libomp", "libgomp", "libiomp")


def canon(name):
    return canonicalize_name(name or "")


def satisfies(specifier, version):
    """True if version meets the specifier; an unparsable version or specifier counts as met."""
    if version is None:
        return False
    if not specifier:
        return True
    try:
        if not isinstance(specifier, SpecifierSet):
            specifier = SpecifierSet(specifier)
        return specifier.contains(version, prereleases=True)
    except Exception:
        return True


def spec_status(version, spec):
    if version is None:
        return "missing"
    if not spec:
        return "ok"
    try:
        ok = SpecifierSet(spec).contains(version, prereleases=True)
    except Exception:
        return "unparsable"
    return "ok" if ok else "outdated"


def req_status(req_str, first_version):
    """(status, dist name) for a pip-style requirement string."""
    try:
        req = Requirement(req_str)
    except Exception:
        return "unparsable", None
    if req.marker is not None:
        try:
            if not req.marker.evaluate({"extra": ""}):
                return "ok", canon(req.name)
        except Exception:
            return "unparsable", canon(req.name)
    version = first_version(canon(req.name))
    return spec_status(version, str(req.specifier)), canon(req.name)


def select_requirers(entries, drop_pip, replaced):
    """Dists whose requirements still count after a conda action.

    entries: [(canonical name, display name, installer, requires)]. Dropped: the pip copies the
    action uninstalls (drop_pip) and every dist of a name the solve relinks (replaced; the solver
    checks conda-to-conda requirements itself).
    """
    out = []
    for name, display, installer, requires in entries:
        if name in drop_pip and installer == "pip":
            continue
        if name in replaced:
            continue
        out.append((display, requires or []))
    return out


def find_breaks(requirers, current, after):
    """Requirements satisfied now but not after the action.

    requirers: [(dist, [requirement strings])]; current: {name: version}; after: {name: version,
    or None when the action removes it}. Markers are evaluated with extra="".
    """
    breaks = []
    for owner, reqs in requirers:
        for req_str in reqs:
            try:
                req = Requirement(req_str)
            except Exception:
                continue
            if req.marker is not None:
                try:
                    if not req.marker.evaluate({"extra": ""}):
                        continue
                except Exception:
                    continue
            name = canon(req.name)
            if name not in after:
                continue
            now = current.get(name)
            if now is None or not satisfies(req.specifier, now):
                continue          # already unmet: not caused by this action
            new = after[name]
            if new is None or not satisfies(req.specifier, new):
                breaks.append({"dist": owner, "requirement": req_str, "target": name,
                               "now": now, "after": new})
    return breaks


def nvidia_orphans(entries):
    """pip nvidia-* dists that no remaining dist requires (fixpoint)."""
    orphan = {n for n, _, inst, _ in entries if n.startswith("nvidia-") and inst == "pip"}
    changed = True
    while changed:
        changed = False
        needed = set()
        for name, _, _, requires in entries:
            if name in orphan:
                continue
            for r in requires or []:
                try:
                    req = Requirement(r)
                    if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                        continue
                    needed.add(canon(req.name))
                except Exception:
                    continue
        keep = orphan & needed
        if keep:
            orphan -= keep
            changed = True
    return sorted(orphan)


def installer_of(dist):
    try:
        return (dist.read_text("INSTALLER") or "").strip().lower()
    except Exception:
        return ""


def dist_location(dist):
    path = getattr(dist, "_path", None)
    return str(path) if path is not None else ""


def omp_libs(folder):
    found = []
    if not os.path.isdir(folder):
        return found
    for root, _dirs, files in os.walk(folder):
        for f in files:
            if f.lower().startswith(OMP_PREFIXES):
                p = os.path.join(root, f)
                found.append({"path": p, "realpath": os.path.realpath(p)})
    return found


def main():
    request = json.loads(sys.stdin.read() or "{}")
    groups = {}
    for d in metadata.distributions():
        try:
            display = d.metadata["Name"]
        except Exception:
            display = None
        if not display:
            continue
        groups.setdefault(canon(display), []).append(d)   # sys.path order: [0] is importable

    def first_version(name):
        lst = groups.get(name)
        return lst[0].version if lst else None

    out = {"python": "%d.%d" % sys.version_info[:2], "prefix": sys.prefix,
           "executable": sys.executable, "dists": {}}
    entries = []
    for name, lst in groups.items():
        out["dists"][name] = [{"name": d.metadata["Name"], "version": d.version,
                               "installer": installer_of(d), "path": dist_location(d)} for d in lst]
        for d in lst:
            entries.append((name, d.metadata["Name"], installer_of(d), d.requires))

    spec_ok = {}
    for c in request.get("specs", []):
        if "req" in c:
            status, dname = req_status(c["req"], first_version)
        else:
            dname = canon(c["name"])
            status = spec_status(first_version(dname), c.get("spec"))
        lst = groups.get(dname or "") or []
        spec_ok[c["key"]] = {"status": status, "version": lst[0].version if lst else None,
                             "installer": installer_of(lst[0]) if lst else None}
    out["spec_ok"] = spec_ok
    out["ver_ok"] = {c["key"]: spec_status(c.get("version"), c.get("spec"))
                     for c in request.get("versions", [])}

    b3d = groups.get("behav3d")
    if b3d:
        info = {"version": b3d[0].version, "url": "", "editable": False, "path": ""}
        try:
            du = json.loads(b3d[0].read_text("direct_url.json") or "{}")
        except Exception:
            du = {}
        url = du.get("url", "")
        info["url"] = url
        info["editable"] = bool((du.get("dir_info") or {}).get("editable"))
        if url.startswith("file:"):
            from urllib.parse import urlparse
            from urllib.request import url2pathname
            info["path"] = os.path.realpath(url2pathname(urlparse(url).path))
        out["behav3d"] = info
    else:
        out["behav3d"] = None

    if request.get("omp"):
        site = sysconfig.get_paths()["purelib"]
        if os.name == "nt":
            lib_dir = os.path.join(sys.prefix, "Library", "bin")
        else:
            lib_dir = os.path.join(sys.prefix, "lib")
        prefix_libs = []
        if os.path.isdir(lib_dir):
            prefix_libs = sorted({os.path.realpath(os.path.join(lib_dir, f)) for f in os.listdir(lib_dir)
                                  if f.lower().startswith(OMP_PREFIXES)})
        cvx = omp_libs(os.path.join(site, "cvxopt", ".dylibs")) + omp_libs(os.path.join(site, "cvxopt.libs"))
        out["omp"] = {"lib_dir": os.path.realpath(lib_dir), "site": site,
                      "torch": omp_libs(os.path.join(site, "torch")),
                      "prefix_lib": prefix_libs, "cvxopt": cvx}

    if "after" in request:
        after = {canon(k): v for k, v in request["after"].items()}
        drop = {canon(n) for n in request.get("drop_pip", [])}
        replaced = {canon(n) for n in request.get("replaced", [])}
        current = {n: lst[0].version for n, lst in groups.items()}
        out["breaks"] = find_breaks(select_requirers(entries, drop, replaced), current, after)

    if request.get("nvidia_orphans"):
        out["nvidia_orphans"] = nvidia_orphans(entries)

    if request.get("pip_records"):
        paths = set()
        for lst in groups.values():
            for d in lst:
                if installer_of(d) != "pip":
                    continue
                for f in d.files or []:
                    try:
                        p = os.path.abspath(str(d.locate_file(f)))
                    except Exception:
                        continue
                    paths.add(os.path.normcase(os.path.normpath(p)))
        out["pip_records"] = sorted(paths)

    print(json.dumps(out))


if __name__ == "__main__":
    main()
'''


def run_probe(py, request, prefix=None):
    """Run PROBE_CODE with the env's Python. Returns the result dict, or None (with a warning)."""
    try:
        res = run_argv([py, "-c", PROBE_CODE], input_text=json.dumps(request), timeout=600,
                       prefix=prefix, cwd=str(INSTALL_DIR))
    except OSError as exc:
        print_warning(f"Could not run the environment's Python ({exc})")
        return None
    lines = res.stdout.strip().splitlines()
    data = _load_json(lines[-1]) if lines else None
    if res.returncode != 0 or not isinstance(data, dict):
        err = (res.stderr.strip().splitlines() or ["no output"])[-1]
        print_warning(f"Environment check failed: {err}")
        return None
    return data


def canonical_name(name):
    return re.sub(r"[-_.]+", "-", (name or "")).lower()


def conda_to_dists(conda_name):
    """Python distribution names a conda package provides, by name only (see CONDA_TO_DIST).

    Used for records whose files are not known; installed records use record_dists().
    """
    raw = (conda_name or "").lower()
    name = canonical_name(conda_name)
    if name in CONDA_TO_DIST:
        return tuple(canonical_name(n) for n in CONDA_TO_DIST[name])
    if raw in CONDA_NO_PYTHON or name.startswith("lib") or raw.startswith("_") or not name:
        return ()
    if name.startswith("python-"):
        return (name[len("python-"):], name)
    return (name,)


def dists_from_files(files):
    """Python dist names from a conda record's file list: its site-packages/*.dist-info (or
    *.egg-info) entries. Vendored metadata deeper down (setuptools/_vendor/...) is ignored. Pure."""
    names = set()
    for rel in files or []:
        parts = re.split(r"[\\/]", str(rel))
        for i, part in enumerate(parts[1:], 1):
            if parts[i - 1].lower() != "site-packages":
                continue
            for suffix in (".dist-info", ".egg-info"):
                if part.lower().endswith(suffix):
                    names.add(canonical_name(part[:-len(suffix)].split("-")[0]))
    return tuple(sorted(n for n in names if n))


def conda_meta_dists(prefix):
    """{exact conda name: Python dist names} from <prefix>/conda-meta/*.json ({} if unreadable)."""
    out = {}
    meta = Path(prefix) / "conda-meta"
    if not meta.is_dir():
        return out
    for f in meta.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("name"):
            out[str(data["name"])] = dists_from_files(data.get("files"))
    return out


def record_dists(rec, requirement=False):
    """Python dist names of a conda record: from its dist-info files when known (installed
    records), else by name. requirement=True leaves out name-only opencv mappings."""
    if rec.get("dists") is not None:
        return tuple(rec["dists"])
    if requirement and (rec.get("name") or "").lower() in NO_REQUIREMENT_MAP:
        return ()
    return conda_to_dists(rec.get("name"))


def find_record(records, name):
    """The conda record for an environment.yml name: exact name first, then the same normalised
    name (preferring a record with Python files, so a metapackage alias is not picked)."""
    if name in records:
        return records[name]
    canon = canonical_name(name)
    matches = [r for k, r in sorted(records.items()) if canonical_name(k) == canon]
    with_dists = [r for r in matches if record_dists(r)]
    return (with_dists or matches or [None])[0]


def yml_dep_dists(name, rec):
    """Python dists checked for an environment.yml conda dependency."""
    return record_dists(rec) if rec else conda_to_dists(name)


def _strip_yaml_scalar(text):
    """Remove an unquoted trailing comment and surrounding quotes from a YAML list item."""
    text = text.strip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        end = text.find(quote, 1)
        return text[1:end] if end > 0 else text[1:]
    return re.split(r"\s+#", text, maxsplit=1)[0].strip()


def parse_environment_yml(text):
    """Small stdlib parser for environment.yml.

    Returns {"name", "channels", "conda": [specs], "pip": [specs], "python": "3.12" or None}.
    Handles the `dependencies:` list and its nested `- pip:` list; comments and quotes stripped.
    """
    result = {"name": None, "channels": [], "conda": [], "pip": [], "python": None}
    section = None
    pip_indent = None
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0 and not stripped.startswith("-"):
            key, _, value = stripped.partition(":")
            section = key.strip()
            pip_indent = None
            if section == "name":
                result["name"] = _strip_yaml_scalar(value)
            continue
        if not stripped.startswith("-"):
            continue
        item = _strip_yaml_scalar(stripped[1:])
        if section == "channels":
            result["channels"].append(item)
        elif section == "dependencies":
            if pip_indent is not None and indent > pip_indent:
                result["pip"].append(item)
                continue
            pip_indent = None
            if item.rstrip(":").strip() == "pip" and item.endswith(":"):
                pip_indent = indent
                continue
            result["conda"].append(item)
    for spec in result["conda"]:
        name, _ = split_conda_spec(spec)
        if name == "python":
            match = re.match(r"^=?=?\s*([0-9]+\.[0-9]+)", spec[len("python"):].strip())
            result["python"] = match.group(1) if match else None
    return result


def load_environment_yml(path=None):
    return parse_environment_yml(Path(path or ENV_FILE).read_text(encoding="utf-8"))


def spec_conda_name(spec):
    """The conda package name of a MatchSpec as written (lowercased, not normalised)."""
    match = re.match(r"^\s*([A-Za-z0-9_.\-]+)", spec or "")
    return match.group(1).lower() if match else ""


def split_conda_spec(spec):
    """'numpy>=2.0,<2.1' -> ('numpy', '>=2.0,<2.1'); 'jupyter >=1.0' -> ('jupyter', '>=1.0')."""
    match = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*(.*)$", spec or "")
    if not match:
        return canonical_name(spec), ""
    return canonical_name(match.group(1)), match.group(2).strip()


def conda_spec_to_pep440(spec):
    """Convert a conda MatchSpec to (name, PEP 440 specifier or None when it can't be converted).

    '' -> '' (presence only); '=1.2' -> '==1.2.*'; '==1.2' stays exact; 'name 1.2' -> '==1.2';
    '>=a,<b' passes through. Build strings ('=*=openblas'), '|' and other forms -> None.
    """
    name, rest = split_conda_spec(spec)
    rest = rest.replace(" ", "")
    if not rest:
        return name, ""
    if "|" in rest or "[" in rest:
        return name, None
    if rest.startswith("==") or rest[:2] in (">=", "<=", "!=", "~=") or rest[:1] in (">", "<"):
        if re.search(r"[^0-9A-Za-z.*,<>=!~+]", rest) or re.search(r"(?<![<>=!~])=(?!=)", rest.replace("==", "")):
            return name, None
        return name, rest
    if rest.startswith("="):
        body = rest[1:]
        if "=" in body or body in ("", "*"):
            return name, None   # build-string pin or bare '*'
        return name, "==" + (body if body.endswith("*") else body + ".*")
    if re.match(r"^[0-9]", rest):
        if "=" in rest or "*" in rest:
            return name, None
        return name, "==" + rest
    return name, None


def normalize_spec(spec):
    """One argv item per spec, inner whitespace removed ('jupyter >=1.0' -> 'jupyter>=1.0')."""
    return re.sub(r"\s+", "", spec or "")


def yml_numpy_spec(deps):
    """The environment.yml numpy spec, e.g. 'numpy>=2.0,<2.1' (None if absent)."""
    for spec in deps.get("conda", []):
        if split_conda_spec(spec)[0] == "numpy":
            return normalize_spec(spec)
    return None


def build_probe_request(deps, records):
    """The probe's spec checks for environment.yml, cellpose and convpaint. Pure."""
    specs, versions = [], []
    for raw in deps.get("conda", []):
        name, pep = conda_spec_to_pep440(raw)
        if name == "python":
            continue
        rec = find_record(records, spec_conda_name(raw))
        for dist in yml_dep_dists(spec_conda_name(raw), rec):
            specs.append({"key": f"conda:{name}:{dist}", "name": dist, "spec": pep or ""})
        if rec and pep:
            versions.append({"key": f"record:{name}", "spec": pep, "version": rec.get("version")})
    for raw in deps.get("pip", []):
        specs.append({"key": f"pip:{raw}", "req": raw})
    specs.append({"key": "cellpose", "req": CELLPOSE_REQ})
    specs.append({"key": "convpaint", "req": CONVPAINT_REQ})
    return {"specs": specs, "versions": versions}


def conda_records(mgr, prefix):
    """Conda (non-pypi) records of the env: {name: record}, or None if the listing failed."""
    try:
        res = run_argv([mgr, "list", "-p", prefix, "--json"], timeout=300)
    except OSError:
        return None
    data = _load_json(res.stdout)
    if not isinstance(data, list):
        return None
    return records_from_list(data, conda_meta_dists(prefix))


def records_from_list(data, meta_dists=None):
    """{exact conda name: record}. Names are kept as conda writes them: typing-extensions (an
    empty metapackage) and typing_extensions (the Python package) are different records.
    meta_dists (conda_meta_dists()) adds each record's Python dist names as "dists"."""
    out = {}
    for rec in data:
        channel = (rec.get("channel") or "").lower()
        if channel == "pypi" or "pypi.org" in (rec.get("base_url") or ""):
            continue
        name = str(rec.get("name") or "")
        out[name] = {
            "name": name, "version": str(rec.get("version", "")),
            "build_string": rec.get("build_string") or rec.get("build") or "",
            "channel": rec.get("channel") or "", "base_url": rec.get("base_url") or ""}
        if meta_dists is not None and name in meta_dists:
            out[name]["dists"] = list(meta_dists[name])
    return out


def collect_env_state(conda_path, deps=None, omp=True):
    """Everything the planner needs, read-only. None if the env or its Python can't be used.

    dists (from the env's importlib.metadata) are the authority for Python packages and who
    installed them; the conda listing is used for conda-only facts (build strings, channels,
    non-Python packages).
    """
    mgr = manager_exe(conda_path)
    prefix = env_prefix(conda_path)
    if not prefix:
        print_warning(f"Could not find the folder of environment '{ENV_NAME}' "
                      f"(neither '{Path(mgr).name} env list' nor '{Path(mgr).name} run' found it).")
        return None
    py = python_in_prefix(prefix)
    if not Path(py).exists():
        print_warning(f"Environment '{ENV_NAME}' has no Python at {py}.")
        return None
    records = conda_records(mgr, prefix)
    if records is None:
        print_warning("Could not list the conda packages of the environment.")
        records = {}
    request = build_probe_request(deps, records) if deps else {}
    request["omp"] = omp
    probe = run_probe(py, request, prefix=prefix)
    if probe is None:
        return None
    return {"prefix": prefix, "python_exe": py, "python": probe.get("python"),
            "dists": probe.get("dists", {}), "spec_ok": probe.get("spec_ok", {}),
            "ver_ok": probe.get("ver_ok", {}), "conda": records,
            "behav3d": probe.get("behav3d"), "omp": probe.get("omp")}


def probe_dists(py, prefix=None):
    data = run_probe(py, {}, prefix=prefix)
    return None if data is None else data.get("dists", {})


# =============================================================================
# UPDATE PLAN (pure functions: no I/O, no third-party imports)
# =============================================================================

Action = namedtuple("Action", "kind label specs reason")
Plan = namedtuple("Plan", "actions warnings blockers not_checked")


def is_conda_forge(rec):
    return "conda-forge" in (rec.get("channel") or "") or "conda-forge" in (rec.get("base_url") or "")


def torch_variant(system, gpu_info, force_cpu, env=None):
    """The one CUDA/CPU decision, shared by the planner and install_pytorch.

    Returns {"kind": "default"|"cuda"|"cpu", "conda_spec", "pip_index", "forced_cpu", "warning"}.
    Linux: CUDA when an NVIDIA GPU is found and the driver supports CUDA >= 12 (the user's
    CONDA_OVERRIDE_CUDA wins; set to empty it means no CUDA).
    """
    env = os.environ if env is None else env
    gpu_info = gpu_info or {}
    out = {"kind": "default", "conda_spec": "pytorch", "pip_index": None,
           "forced_cpu": bool(force_cpu), "warning": None}
    wants_cuda = gpu_info.get("recommended") == "cuda" and not force_cpu
    if system == "Darwin":
        return out
    if system == "Windows":
        out["kind"] = "cuda" if wants_cuda else "cpu"
        out["pip_index"] = PYTORCH_INDEX + (CUDA_VERSION if wants_cuda else "cpu")
        return out
    # Linux
    out["kind"], out["conda_spec"] = "cpu", "pytorch=*=cpu*"
    if not wants_cuda:
        return out
    if "CONDA_OVERRIDE_CUDA" in env:
        version = (env.get("CONDA_OVERRIDE_CUDA") or "").strip()
        if not version:
            out["warning"] = "CONDA_OVERRIDE_CUDA is set to empty: installing the CPU build of PyTorch."
            return out
    else:
        version = gpu_info.get("cuda_driver_version") or ""
    try:
        major = int(version.split(".")[0])
    except ValueError:
        major = 0
    if major >= 12:
        out["kind"], out["conda_spec"] = "cuda", "pytorch=*=cuda*"
    else:
        out["warning"] = (f"The NVIDIA driver supports CUDA {version or 'unknown'}; conda-forge PyTorch "
                          "needs CUDA 12 or newer. Installing the CPU build (update the driver, or set "
                          "CONDA_OVERRIDE_CUDA, to get the CUDA build).")
    return out


def torch_problem(state, system, variant):
    """Why the env's PyTorch needs (re)installing, or None if it is fine."""
    dists = state.get("dists", {})
    conda = state.get("conda", {})
    if not dists.get("torch"):
        return "PyTorch is not installed"
    if system == "Windows":
        return None          # Windows: pip wheel, unchanged
    for dist_name, rec_name in (("torch", "pytorch"), ("torchvision", "torchvision")):
        copies = dists.get(dist_name) or []
        if not copies:
            return f"{dist_name} is not installed"
        not_conda = [d for d in copies if d.get("installer") != "conda"]
        if not_conda:
            return (f"{dist_name} {not_conda[0].get('version')} was installed by "
                    f"{not_conda[0].get('installer') or 'an unknown installer'}, not from conda-forge")
        rec = conda.get(rec_name)
        if not rec:
            return f"no conda package '{rec_name}' found"
        if not is_conda_forge(rec):
            return f"{rec_name} comes from '{rec.get('channel')}', not conda-forge"
        build = (rec.get("build_string") or "").lower()
        if "mkl" in build:
            return f"{rec_name} is an MKL build ({rec.get('build_string')})"
        if dist_name == "torch":
            if variant.get("kind") == "cuda" and "cuda" not in build:
                return f"PyTorch is a CPU build ({rec.get('build_string')}), but a CUDA build is wanted"
            if variant.get("forced_cpu") and "cuda" in build:
                return f"PyTorch is a CUDA build ({rec.get('build_string')}), but CPU-only was asked for"
    return None


def find_duplicates(dists):
    """{name: [versions/installers]} for names with more than one dist-info."""
    return {name: [f"{d.get('version')} ({d.get('installer') or 'unknown'})" for d in lst]
            for name, lst in sorted(dists.items()) if len(lst) > 1}


def find_shadowed(state):
    """Conda records whose importable Python copy was installed by pip: {conda name: text}."""
    out = {}
    dists = state.get("dists", {})
    for rec_name, rec in sorted(state.get("conda", {}).items()):
        for dist in record_dists(rec):
            copies = dists.get(dist) or []
            if copies and copies[0].get("installer") == "pip":
                out[rec_name] = (f"conda {rec.get('version')} is shadowed by pip {copies[0].get('version')}")
                break
    return out


def duplicate_warnings(state, include_shadowed=True):
    out = []
    dups = find_duplicates(state.get("dists", {}))
    if dups:
        out.append("More than one installed copy (dist-info) of: "
                   + "; ".join(f"{n} [{', '.join(v)}]" for n, v in dups.items())
                   + ". Only the first is used. Not changed automatically: to clean up one, run "
                   "'python -m pip uninstall <name>' in the environment until one copy is left, "
                   "then re-run the update.")
    shadow = shadow_message(state) if include_shadowed else None
    if shadow:
        out.append(shadow)
    return out


def shadow_message(state):
    """'Conda packages shadowed by a pip copy: ...', or None."""
    shadowed = find_shadowed(state)
    if not shadowed:
        return None
    return ("Conda packages shadowed by a pip copy: "
            + "; ".join(f"{n} ({t})" for n, t in shadowed.items())
            + ". The pip copy is the one Python imports. Not changed automatically.")


def _conda_dep_status(raw, state, not_checked, warnings):
    """None if the environment.yml conda dep is fine, else the reason to install it."""
    name, pep = conda_spec_to_pep440(raw)
    rec = find_record(state.get("conda", {}), spec_conda_name(raw))
    dep_dists = yml_dep_dists(spec_conda_name(raw), rec)
    spec_ok = state.get("spec_ok", {})
    ver_ok = state.get("ver_ok", {})
    if pep is None:
        not_checked.append(raw)
        present = rec or any((spec_ok.get(f"conda:{name}:{d}") or {}).get("status") not in (None, "missing")
                             for d in dep_dists)
        return None if present else "missing"
    found = [spec_ok[f"conda:{name}:{d}"] for d in dep_dists
             if (spec_ok.get(f"conda:{name}:{d}") or {}).get("status") not in (None, "missing")]
    if found:
        status = found[0]["status"]
        if status == "unparsable":
            not_checked.append(raw)
            return None
        if status == "ok":
            return None
        if rec and ver_ok.get(f"record:{name}") == "ok":
            warnings.append(f"{name}: the conda package ({rec.get('version')}) meets '{raw}', but the "
                            f"pip copy Python imports ({found[0].get('version')}) does not. Not changed "
                            "automatically.")
            return None
        return f"installed {found[0].get('version')}, needs {pep}"
    if rec:      # a non-Python conda package (or no dist-info)
        status = ver_ok.get(f"record:{name}")
        if status == "outdated":
            return f"installed {rec.get('version')}, needs {pep}"
        if status == "unparsable":
            not_checked.append(raw)
        return None
    return "missing"


def plan_update(state, deps, system, gpu_info, force_cpu, project_root, opts=None):
    """What an update has to do, in order. Pure: no I/O, no third-party imports.

    state: from collect_env_state(); deps: parse_environment_yml(); opts: {"skip_behav3d",
    "with_cellpose_sam", "env": mapping for torch_variant}. Returns Plan(actions, warnings,
    blockers, not_checked).
    """
    opts = opts or {}
    actions, warnings, blockers, not_checked = [], [], [], []
    conda = state.get("conda", {})
    spec_ok = state.get("spec_ok", {})

    yml_python = deps.get("python")
    if yml_python and state.get("python") and state["python"] != yml_python:
        blockers.append(f"The environment has Python {state['python']}, environment.yml needs "
                        f"{yml_python}. Python cannot be changed in place: use --reinstall "
                        "(menu option 3) for a clean install.")

    # 1. installer extras (OpenCL loader; OpenBLAS + nomkl)
    extras, reasons = [], []
    ocl = {"Darwin": "ocl_icd_wrapper_apple", "Linux": "ocl-icd-system"}.get(system)
    if ocl and ocl not in conda:
        extras.append(ocl)
        reasons.append(f"{ocl} missing")
    if system != "Windows":
        libblas = conda.get("libblas")
        blas_ok = bool(libblas) and "openblas" in (libblas.get("build_string") or "")
        if "nomkl" not in conda or not blas_ok:
            extras += ["igraph", "blas=*=openblas", "nomkl"]
            reasons.append("nomkl missing" if "nomkl" not in conda else "BLAS is not OpenBLAS")
    if extras:
        actions.append(Action("extras", "OpenCL loader / OpenBLAS + nomkl", extras, "; ".join(reasons)))

    # 2. environment.yml conda dependencies
    specs, reasons = [], []
    for raw in deps.get("conda", []):
        if split_conda_spec(raw)[0] == "python":
            continue
        reason = _conda_dep_status(raw, state, not_checked, warnings)
        if reason:
            specs.append(normalize_spec(raw))
            reasons.append(f"{split_conda_spec(raw)[0]}: {reason}")
    if specs:
        actions.append(Action("conda_install", "conda packages from environment.yml", specs,
                              "; ".join(reasons)))

    # 3. PyTorch
    variant = torch_variant(system, gpu_info, force_cpu, opts.get("env"))
    problem = torch_problem(state, system, variant)
    if problem:
        actions.append(Action("torch", "PyTorch", [variant["conda_spec"], "torchvision"]
                              if system != "Windows" else ["torch", "torchvision"], problem))
    if variant.get("warning"):
        warnings.append(variant["warning"])

    # 4. environment.yml pip dependencies
    specs, reasons = [], []
    for raw in deps.get("pip", []):
        res = spec_ok.get(f"pip:{raw}") or {}
        status = res.get("status")
        if status == "unparsable":
            not_checked.append(raw)
        elif status in ("missing", "outdated"):
            specs.append(normalize_spec(raw))
            reasons.append(f"{raw}: " + ("missing" if status == "missing"
                                         else f"installed {res.get('version')}"))
    if specs:
        actions.append(Action("pip_install", "pip packages from environment.yml", specs,
                              "; ".join(reasons)))

    # 5. Cellpose and ConvPaint
    cp = spec_ok.get("cellpose") or {}
    if cp.get("status") in ("missing", "outdated"):
        actions.append(Action("cellpose", "Cellpose", [CELLPOSE_INSTALL],
                              "missing" if cp.get("status") == "missing"
                              else f"installed {cp.get('version')}, needs {CELLPOSE_REQ}"))
    if (spec_ok.get("convpaint") or {}).get("status") == "missing":
        actions.append(Action("convpaint", "ConvPaint", [CONVPAINT_REQ], "missing"))

    # 6. the BEHAV3D package itself (editable install of this checkout)
    if not opts.get("skip_behav3d"):
        b3d = state.get("behav3d")
        reason = None
        if not b3d:
            reason = "not installed"
        elif not b3d.get("editable"):
            reason = "not an editable install of this folder"
        elif not b3d.get("path") or not _same_path(b3d["path"], project_root):
            reason = f"installed from {b3d.get('path') or 'another location'}, not {project_root}"
        if reason:
            actions.append(Action("behav3d", "BEHAV3D package", [str(project_root)], reason))

    # 7. optional Cellpose-SAM sidecar
    if opts.get("with_cellpose_sam"):
        actions.append(Action("cellpose_sam", "Cellpose-SAM", [], "requested (--with-cellpose-sam)"))

    warnings.extend(duplicate_warnings(state))
    return Plan(actions, warnings, blockers, not_checked)


def torch_needs_migration(conda_path):
    """(bool, reason): does ENV_NAME's PyTorch need reinstalling from conda-forge?

    For SmartMicroscopy's update: reads ENV_NAME at call time. Windows always answers False
    (pip torch is unchanged there).
    """
    system = get_platform()
    if system == "Windows":
        return False, "Windows keeps the pip PyTorch wheel"
    state = collect_env_state(conda_path, omp=False)
    if state is None:
        return False, f"environment '{ENV_NAME}' could not be checked"
    variant = torch_variant(system, get_gpu_info(), False)
    problem = torch_problem(state, system, variant)
    return (True, problem) if problem else (False, "PyTorch comes from conda-forge")


# =============================================================================
# CONDA STEPS (preflight, guard, pip-copy removal, rollback)
# =============================================================================

def protective_pins(state, deps, system):
    """Pins added to every update-mode conda command, so a solve cannot move Python, push numpy
    past cellpose's limit or switch to MKL."""
    pins = []
    if state.get("python"):
        pins.append(f"python={state['python']}")
    numpy = yml_numpy_spec(deps)
    if numpy:
        pins.append(numpy)
    if system != "Windows":
        pins += ["nomkl", "blas=*=openblas"]
    return pins


def conda_install_argv(mgr, prefix, specs, pins=(), extra=()):
    seen, items = set(), []
    for spec in list(specs) + list(pins):
        spec = normalize_spec(spec)
        if spec and spec not in seen:
            seen.add(spec)
            items.append(spec)
    return [mgr, "install", "-p", str(prefix), "-c", "conda-forge", "-y"] + items + list(extra)


def parse_solve(text):
    """Dry-run --json output -> {"success", "link", "unlink", "message"}."""
    data = _load_json(text)
    if not isinstance(data, dict):
        return {"success": False, "link": [], "unlink": [], "message": "no JSON output from the solver"}
    actions = data.get("actions") or {}

    def recs(key):
        out = []
        for r in actions.get(key) or []:
            if isinstance(r, dict):
                out.append({"name": str(r.get("name") or "").lower(), "version": str(r.get("version", "")),
                            "build_string": r.get("build_string") or r.get("build") or "",
                            "channel": r.get("channel") or ""})
        return out
    success = bool(data.get("success", True)) and not data.get("error")
    message = data.get("message") or data.get("error") or ""
    if data.get("solver_problems"):
        message = "; ".join(str(p) for p in data["solver_problems"])
    return {"success": success, "link": recs("LINK"), "unlink": recs("UNLINK"), "message": message}


def solve_record_dists(r, state, requirement=False):
    """Python dists of a solve record: those of the installed record of the same name when its
    files are known, else by name (record_dists)."""
    installed = (state or {}).get("conda", {}).get(r["name"])
    if installed and installed.get("dists") is not None:
        return tuple(installed["dists"])
    return record_dists({"name": r["name"]}, requirement=requirement)


def solve_dist_names(records, state=None, requirement=False):
    names = set()
    for r in records:
        names.update(solve_record_dists(r, state, requirement))
    return names


def uninstall_set(solve, state, torch_action=False):
    """Pip-owned dists to remove before the conda step: every name the solve links or unlinks
    that has a pip copy, plus (torch action) the pip torch family."""
    touched = solve_dist_names(solve["link"], state) | solve_dist_names(solve["unlink"], state)
    if torch_action:
        touched |= set(TORCH_FAMILY)
    dists = state.get("dists", {})
    return sorted(n for n in touched if any(d.get("installer") == "pip" for d in dists.get(n, [])))


def breaks_request(solve, state, uninstall, deps):
    """Probe request for the requirement-break check (and the numpy range check)."""
    after = {}
    for r in solve["link"]:
        for d in solve_record_dists(r, state, requirement=True):
            after[d] = r["version"]
    for r in solve["unlink"]:
        for d in solve_record_dists(r, state, requirement=True):
            after.setdefault(d, None)             # UNLINK-only = removed
    dists = state.get("dists", {})
    for n in uninstall:
        if n not in after and not any(d.get("installer") == "conda" for d in dists.get(n, [])):
            after[n] = None                       # pip copy removed and nothing replaces it
    request = {"after": after, "drop_pip": list(uninstall),
               "replaced": sorted(solve_dist_names(solve["link"], state, requirement=True))}
    numpy = [r for r in solve["link"] if r["name"] == "numpy"]
    np_spec = conda_spec_to_pep440(yml_numpy_spec(deps) or "numpy")[1]
    if numpy and np_spec:
        request["versions"] = [{"key": "numpy", "spec": np_spec, "version": numpy[0]["version"]}]
    return request


def guard_verdict(solve, state, system, uninstall, probe_result):
    """(apply?, reasons to skip, allowed changes) for a conda action's dry-run solve. Pure.

    Skipped only for: Python in LINK/UNLINK; a protected pin moving (numpy outside the
    environment.yml range, nomkl removed, a non-OpenBLAS libblas); a touched conda record whose
    pip copy is not being removed (safety net); a requirement break of a remaining package.
    """
    reasons = []
    link = {r["name"]: r for r in solve["link"]}
    unlink = {r["name"]: r for r in solve["unlink"]}
    if "python" in link or "python" in unlink:
        old = unlink.get("python", {}).get("version", "?")
        reasons.append(f"Python would change ({old} -> {link.get('python', {}).get('version', 'removed')})")
    if (probe_result.get("ver_ok") or {}).get("numpy") == "outdated":
        reasons.append(f"numpy would move to {link['numpy']['version']}, outside environment.yml's range")
    if system != "Windows":
        if "nomkl" in unlink and "nomkl" not in link:
            reasons.append("nomkl would be removed")
        if "libblas" in link and "openblas" not in link["libblas"]["build_string"]:
            reasons.append(f"BLAS would switch to {link['libblas']['build_string']}")
    dists = state.get("dists", {})
    for name in sorted(set(link) | set(unlink)):
        for d in solve_record_dists(link.get(name) or unlink[name], state):
            if any(x.get("installer") == "pip" for x in dists.get(d, [])) and d not in uninstall:
                reasons.append(f"{d} has a pip copy that this step would not remove")
    for b in probe_result.get("breaks") or []:
        new = b.get("after")
        reasons.append(f"{b['dist']} requires {b['requirement']}, but {b['target']} would "
                       + (f"become {new}" if new else "be removed"))
    changes = []
    for name in sorted(set(link) | set(unlink)):
        old = unlink.get(name)
        new = link.get(name)
        if old and new:
            changes.append(f"{name} {old['version']} -> {new['version']} ({new['build_string']})")
        elif new:
            changes.append(f"{name} {new['version']} ({new['build_string']}) new")
        else:
            changes.append(f"{name} {old['version']} removed")
    return (not reasons), reasons, changes


def pytorch_label_index(version):
    """'2.9.0+cu128' -> https://download.pytorch.org/whl/cu128; no label -> None (PyPI)."""
    if "+" not in (version or ""):
        return None
    label = version.split("+", 1)[1]
    if re.match(r"^(cu[0-9]+|cpu|rocm[0-9.]+|xpu)$", label):
        return PYTORCH_INDEX + label
    return None


def pip_download_argv(py, name, version, dest):
    argv = [py, "-m", "pip", "download", "--no-deps", "-d", str(dest), f"{name}=={version}"]
    index = pytorch_label_index(version)
    return argv + (["--index-url", index] if index else [])


def pip_restore_argv(py, name, version, dest):
    """Reinstall a removed pip copy from the wheel downloaded before the removal (offline)."""
    return [py, "-m", "pip", "install", "--no-deps", "--no-index", "--find-links", str(dest),
            f"{name}=={version}"]


def record_for_dist(state, dist_name):
    """The conda record that provides a Python dist (reverse of record_dists). Records whose
    dist-info files are known come first; a file-less metapackage never matches."""
    matches = [rec for _name, rec in sorted(state.get("conda", {}).items())
               if dist_name in record_dists(rec)]
    matches.sort(key=lambda rec: rec.get("dists") is None)
    return matches[0] if matches else None


def exact_record_spec(rec):
    """'<name>=<version>=<build>': the exact build of a conda record."""
    return f"{rec['name']}={rec['version']}={rec['build_string']}"


def record_channel(rec):
    return "conda-forge" if is_conda_forge(rec) else (rec.get("base_url") or rec.get("channel") or "conda-forge")


def conda_restore_argv(mgr, prefix, rec, download_only=False, dry_run=False):
    """Force-reinstall of one exact conda build (rollback only; no pins)."""
    argv = [mgr, "install", "-p", str(prefix), "-c", record_channel(rec), "-y", "--force-reinstall"]
    if download_only:
        argv.append("--download-only")
    if dry_run:
        argv += ["--dry-run", "--json"]
    return argv + [exact_record_spec(rec)]


def removed_dists(before, after):
    """Dist-infos present before and gone after: [(name, version, installer)]."""
    def keyset(dists):
        return {(n, d.get("version"), d.get("installer"), d.get("path")) for n, lst in dists.items() for d in lst}
    return sorted((n, v, i) for n, v, i, _ in keyset(before) - keyset(after))


def conda_meta_files(prefix, names=None):
    """Normalized absolute paths of the files the conda records own (optionally only `names`)."""
    out = set()
    meta = Path(prefix) / "conda-meta"
    if not meta.is_dir():
        return out
    for f in meta.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if names is not None and data.get("name") not in names:
            continue
        for rel in data.get("files") or []:
            out.add(os.path.normcase(os.path.normpath(os.path.join(str(prefix), rel))))
    return out


def clobber_overlap(prefix, py, names=None):
    """Files owned by both a conda record and a pip-installed dist (stdlib + the probe)."""
    data = run_probe(py, {"pip_records": True}, prefix=prefix)
    if data is None:
        return None
    return sorted(conda_meta_files(prefix, names) & set(data.get("pip_records") or []))


class UpdateContext:
    """Per-run settings and bookkeeping for the conda/pip steps."""

    def __init__(self, conda_path, deps=None, dry_run=False):
        self.conda_path = conda_path
        self.mgr = manager_exe(conda_path)
        self.deps = deps if deps is not None else load_environment_yml()
        self.dry_run = dry_run
        self.system = get_platform()
        self.backup_dir = None
        self.recovery = []

    def ensure_backup_dir(self, state):
        if self.backup_dir is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.backup_dir = Path(state["prefix"]) / "behav3d_update_backups" / stamp
            self.backup_dir.mkdir(parents=True, exist_ok=True)
        return self.backup_dir


def write_snapshot(ctx, state):
    """Record what is installed before anything changes: <prefix>/behav3d_update_backups/."""
    folder = ctx.ensure_backup_dir(state)
    lines = ["# Python packages before the update (name==version  # installer)"]
    for name, lst in sorted(state.get("dists", {}).items()):
        for d in lst:
            lines.append(f"{d.get('name') or name}=={d.get('version')}  # {d.get('installer') or 'unknown'}")
    res = run_argv([ctx.mgr, "list", "-p", state["prefix"], "--explicit"], timeout=300)
    lines += ["", "# conda list --explicit", res.stdout.strip()]
    path = folder / "snapshot.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print_info(f"Snapshot of the environment saved: {path}")
    return path


def preflight(ctx, state, specs, pins):
    argv = conda_install_argv(ctx.mgr, state["prefix"], specs, pins, ["--dry-run", "--json"])
    res = run_argv(argv, timeout=1800)
    solve = parse_solve(res.stdout)
    if res.returncode != 0 and solve["success"]:
        solve["success"] = False
        solve["message"] = solve["message"] or (res.stderr.strip().splitlines() or ["solve failed"])[-1]
    return solve


def conda_action(ctx, state, kind, specs, label=None):
    """Run one conda step (extras, conda_install or torch) the safe way. Returns True on success.

    1. dry-run --json solve with the protective pins (read-only); stop if it fails;
    2. guard: skip if Python, a protected pin or a dependent's requirement would break;
    3. pip copies of touched names (and pip torch for the torch step) get removed first; their
       wheels and the conda builds they may hide are downloaded first, for the rollback;
    4. the real install; if it fails, the removed copies are put back.
    In ctx.dry_run, stops after step 2 and only reports.
    """
    label = label or kind
    pins = protective_pins(state, ctx.deps, ctx.system)
    solve = preflight(ctx, state, specs, pins)
    real_argv = conda_install_argv(ctx.mgr, state["prefix"], specs, pins)
    if not solve["success"]:
        print_error(f"{label}: the conda solve failed: {solve['message'] or 'no details'}")
        if kind == "torch" and any("cuda" in s for s in specs):
            print_info("For the CUDA build: set CONDA_OVERRIDE_CUDA to your driver's CUDA version "
                       "(for example 12.8), or use --cpu-only.")
        return False
    if not solve["link"] and not solve["unlink"]:
        leftover = uninstall_set(solve, state, torch_action=(kind == "torch"))
        if leftover:
            # conda already has these, but a pip copy sits on top. Removing the pip copy can take
            # files conda owns, and nothing here would relink them, so this is left to the user.
            print_warning(f"{label}: conda already has these packages, but pip copies of "
                          f"{', '.join(leftover)} are installed on top. Not changed automatically. "
                          "To fix: 'python -m pip uninstall " + " ".join(leftover) + "' in the "
                          "environment, then reinstall the conda packages with "
                          "'<manager> install --force-reinstall' for the same names.")
            return False
        print_success(f"{label}: already satisfied")
        return True

    torch_step = kind == "torch"
    removal = uninstall_set(solve, state, torch_action=torch_step)
    probe = run_probe(state["python_exe"], breaks_request(solve, state, removal, ctx.deps),
                      prefix=state["prefix"])
    if not isinstance(probe, dict) or not isinstance(probe.get("breaks"), list):
        # Fail closed: without the requirement check nothing says the step is safe.
        print_warning(f"{label}: skipped, because the requirement check in the environment did "
                      "not run (see the message above).")
        print_info("If you are sure, run this command yourself:")
        print_info("  " + show_argv(real_argv))
        return False
    ok, reasons, changes = guard_verdict(solve, state, ctx.system, removal, probe)
    print_info(f"{label}: conda changes: " + ("; ".join(changes) or "none"))
    if removal:
        print_info(f"{label}: pip copies to remove first: {', '.join(removal)}")
    if not ok:
        print_warning(f"{label}: skipped, because: " + "; ".join(reasons))
        print_info("Run with --dry-run to see the full list, or run this command yourself:")
        print_info("  " + show_argv(real_argv))
        return False
    if ctx.dry_run:
        print_info(f"{label}: would run: {show_argv(real_argv)}")
        return True

    py, prefix = state["python_exe"], state["prefix"]
    # Download what a rollback needs before anything is removed.
    if run_argv(real_argv + ["--download-only"], capture=False).returncode != 0:
        print_error(f"{label}: downloading the packages failed; nothing was changed.")
        return False
    folder = ctx.ensure_backup_dir(state)    # only once the download worked
    dists = state.get("dists", {})
    wheels = folder / "wheels" / kind      # per step: a failed step's restore commands keep theirs
    for name in removal:
        for d in dists.get(name, []):
            if d.get("installer") != "pip":
                continue
            if run_argv(pip_download_argv(py, name, d["version"], wheels), capture=False,
                       prefix=prefix).returncode != 0:
                print_error(f"{label}: could not download {name}=={d['version']} for a rollback; "
                            "nothing was changed.")
                return False
        rec = record_for_dist(state, name)
        if rec and run_argv(conda_restore_argv(ctx.mgr, prefix, rec, download_only=True),
                            capture=False).returncode != 0:
            print_error(f"{label}: could not download {exact_record_spec(rec)} for a rollback; "
                        "nothing was changed.")
            return False

    # Remove the pip copies: repeat until no pip dist-info is left for the name.
    before = now = dists
    for name in removal:
        for _attempt in range(3):
            run_argv([py, "-m", "pip", "uninstall", "-y", name], capture=False, prefix=prefix)
            probed = probe_dists(py, prefix)
            if probed is None:
                continue                  # could not check: not counted as removed
            now = probed
            if not any(d.get("installer") == "pip" for d in now.get(name, [])):
                break
        else:
            print_error(f"{label}: pip copy of {name} could not be removed; the conda step is not run.")
            rollback(ctx, state, removed_dists(before, probe_dists(py, prefix) or now), wheels)
            return False
    removed = removed_dists(before, probe_dists(py, prefix) or now)

    env = dict(os.environ)
    env["CONDA_SAFETY_CHECKS"] = "warn"
    env["CONDA_PATH_CONFLICT"] = "warn"
    print_info(f"Running: {show_argv(real_argv)}")
    if run_argv(real_argv, capture=False, env=env).returncode != 0:
        print_error(f"{label}: the conda install failed; restoring the removed packages.")
        rollback(ctx, state, removed, wheels)
        return False

    link_names = {r["name"] for r in solve["link"]}
    touched = link_names | {r["name"] for r in solve["unlink"]}
    restore_unlinked_conda_copies(ctx, state, removed, touched)
    overlap = clobber_overlap(prefix, py, link_names)
    if overlap:
        print_warning(f"{label}: {len(overlap)} file(s) belong to both a conda package and a pip "
                      f"package, e.g. {overlap[0]}")
    if torch_step and ctx.system == "Linux":
        orphans = (run_probe(py, {"nvidia_orphans": True}, prefix=prefix) or {}).get("nvidia_orphans") or []
        if orphans:
            print_step("Removing pip NVIDIA wheels that nothing needs any more: " + ", ".join(orphans))
            run_argv([py, "-m", "pip", "uninstall", "-y"] + orphans, capture=False, prefix=prefix)
    remove_rollback_wheels(wheels)
    print_success(f"{label}: done")
    return True


def remove_rollback_wheels(wheels):
    """After a successful step: delete its rollback wheels (snapshot.txt stays)."""
    shutil.rmtree(str(wheels), ignore_errors=True)
    try:
        wheels.parent.rmdir()          # wheels/ itself, once no step folder is left
    except OSError:
        pass


def conda_copies_to_restore(state, removed, touched_names, now):
    """Conda dist-infos the pip-copy removal took (pip removed the conda copy first) whose record
    the conda step did not touch: [(name, version, "conda")] still missing in `now`. Records in
    the solve's LINK were relinked; UNLINK-only records were removed on purpose. Pure."""
    out = []
    for name, version, installer in removed:
        if installer != "conda":
            continue
        rec = record_for_dist(state, name)
        if not rec or rec["name"] in touched_names:
            continue
        if any(d.get("installer") == "conda" for d in now.get(name, [])):
            continue
        out.append((name, version, installer))
    return out


def restore_unlinked_conda_copies(ctx, state, removed, touched_names):
    """After a successful conda step, put back conda copies removed by accident (as rollback)."""
    if not any(i == "conda" for _n, _v, i in removed):
        return
    now = probe_dists(state["python_exe"], state["prefix"]) or {}
    missing = conda_copies_to_restore(state, removed, touched_names, now)
    if missing:
        print_step("Restoring conda packages that the pip removal took: "
                   + ", ".join(n for n, _v, _i in missing))
        rollback(ctx, state, missing, None)


def rollback_argvs(ctx, state, removed, wheels):
    """The restore commands for dist-infos removed before a failed conda step."""
    py, prefix = state["python_exe"], state["prefix"]
    pip_cmds, conda_cmds = [], []
    for name, version, installer in removed:
        if installer == "pip":
            pip_cmds.append(pip_restore_argv(py, name, version, wheels))
        elif installer == "conda":
            rec = record_for_dist(state, name)
            if rec:
                conda_cmds.append((rec, conda_restore_argv(ctx.mgr, prefix, rec)))
    return pip_cmds, conda_cmds


def rollback(ctx, state, removed, wheels):
    """Put back what the pip-copy removal took away (pip copies; conda copies hit by accident)."""
    pip_cmds, conda_cmds = rollback_argvs(ctx, state, removed, wheels)
    failed = []
    for argv in pip_cmds:
        if run_argv(argv, capture=False, prefix=state["prefix"]).returncode != 0:
            failed.append(argv)
    for rec, argv in conda_cmds:
        check = parse_solve(run_argv(conda_restore_argv(ctx.mgr, state["prefix"], rec, dry_run=True),
                                     timeout=1800).stdout)
        name = rec["name"]
        if not ({r["name"] for r in check["link"]} == {r["name"] for r in check["unlink"]} == {name}):
            print_warning(f"Restoring {exact_record_spec(rec)} would change other packages; not run.")
            failed.append(argv)
            continue
        if run_argv(argv, capture=False).returncode != 0:
            failed.append(argv)
    if failed:
        print_error("Some packages could not be restored. Run these commands yourself:")
        for argv in failed:
            print_info("  " + show_argv(argv))
            ctx.recovery.append(argv)
    elif pip_cmds or conda_cmds:
        print_success("Removed packages restored.")


# =============================================================================
# PIP STEPS (torch-dependent steps run with a constraints file)
# =============================================================================

def pip_constraint_lines(dists, deps):
    """PIP_CONSTRAINT content: the installed torch/torchvision, and numpy's environment.yml range.
    setuptools, wheel and pip are never pinned."""
    lines = []
    for name in ("torch", "torchvision"):
        copies = dists.get(name) or []
        if copies:
            lines.append(f"{name}=={copies[0]['version']}")
    numpy = yml_numpy_spec(deps)
    if numpy:
        lines.append(numpy)
    return lines


def pip_context(conda_path, need_conda_torch, step_label):
    """(python, env with PIP_CONSTRAINT, constraint file, dists) for a pip step, or None (after an
    error message) if the env can't be used or, for torch-dependent steps on macOS/Linux, torch
    is not the conda-forge build."""
    prefix = env_prefix(conda_path)
    py = python_in_prefix(prefix) if prefix else None
    if not py or not Path(py).exists():
        print_error(f"{step_label}: could not find the Python of environment '{ENV_NAME}'.")
        return None
    dists = probe_dists(py, prefix)
    if dists is None:
        return None
    if need_conda_torch and get_platform() != "Windows":
        torch_copies = dists.get("torch") or []
        if not torch_copies or torch_copies[0].get("installer") != "conda":
            print_error(f"{step_label}: refused, because PyTorch "
                        + ("is not installed" if not torch_copies else "does not come from conda-forge")
                        + ". torch must come from conda-forge: run your installer's update "
                        "(for BEHAV3D: python installation/install_behav3d.py --update).")
            return None
    try:
        deps = load_environment_yml()
    except OSError:
        deps = {"conda": []}
    handle, path = tempfile.mkstemp(prefix="behav3d_pip_constraints_", suffix=".txt")
    with os.fdopen(handle, "w") as f:
        f.write("\n".join(pip_constraint_lines(dists, deps)) + "\n")
    env = dict(os.environ)
    env["PIP_CONSTRAINT"] = path
    return py, env, path, prefix


def run_pip_step(conda_path, step_label, pip_args, need_conda_torch):
    """`python -m pip install <pip_args>` in the env, with the PIP_CONSTRAINT file."""
    ctx = pip_context(conda_path, need_conda_torch, step_label)
    if ctx is None:
        return False
    py, env, path, prefix = ctx
    argv = [py, "-m", "pip", "install"] + list(pip_args)
    try:
        print_info(f"Running: {show_argv(argv)}")
        return run_argv(argv, capture=False, env=env, prefix=prefix).returncode == 0
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# =============================================================================
# PYTORCH INSTALLATION
# =============================================================================

def install_pytorch(conda_path, gpu_info, force_cpu=False):
    """Install PyTorch with appropriate backend.

    macOS/Linux: conda-forge pytorch + torchvision (one OpenMP runtime with scikit-learn), via
    conda_action(): pip copies of torch are removed first and restored if the install fails.
    Linux picks pytorch=*=cuda* or pytorch=*=cpu* (torch_variant); macOS's default build has MPS.
    Windows: unchanged pip wheel (CUDA or CPU index). torchaudio is not installed (unused).
    """
    return _install_pytorch(conda_path, gpu_info, force_cpu)


def _install_pytorch(conda_path, gpu_info, force_cpu=False, ctx=None):
    """install_pytorch() with the update run's UpdateContext (one backup folder per run, and
    recovery commands that reach the final summary). ctx=None: a context of its own."""
    print_step("Installing PyTorch...")
    system = get_platform()
    variant = torch_variant(system, gpu_info, force_cpu)
    if variant["warning"]:
        print_warning(variant["warning"])
    if force_cpu:
        print_info("Installing CPU-only version (forced)")
    elif variant["kind"] == "cuda":
        print_info(f"Installing CUDA version (GPU: {gpu_info.get('nvidia_gpu_name')})")
    elif system == "Darwin":
        print_info("Installing the macOS build (MPS on Apple Silicon)")
    else:
        print_info("Installing CPU-only version")

    try:
        if system == "Windows":
            prefix = env_prefix(conda_path)
            py = python_in_prefix(prefix) if prefix else None
            if not py or not Path(py).exists():
                print_error(f"Could not find the Python of environment '{ENV_NAME}'.")
                return False
            argv = [py, "-m", "pip", "install", "torch", "torchvision",
                    "--index-url", variant["pip_index"]]
            print_info(f"Running: {show_argv(argv)}")
            ok = run_argv(argv, capture=False, prefix=prefix).returncode == 0
        else:
            if ctx is None:
                ctx = UpdateContext(conda_path)
            state = collect_env_state(conda_path, omp=False)
            if state is None:
                print_error(f"Could not check environment '{ENV_NAME}'.")
                return False
            ok = conda_action(ctx, state, "torch", [variant["conda_spec"], "torchvision"],
                              label="PyTorch (conda-forge)")
        if ok:
            print_success("PyTorch installed successfully")
        else:
            print_error("Failed to install PyTorch.")
        return ok
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        print_error(f"Failed to install PyTorch: {e}")
        return False

# =============================================================================
# CELLPOSE INSTALLATION
# =============================================================================

def install_cellpose(conda_path, gpu_info, force_cpu=False):
    """Install Cellpose with appropriate backend."""
    print_step("Installing Cellpose with GUI support...")
    # Cellpose uses the GPU if PyTorch has CUDA support. [gui] brings pyqtgraph and the other GUI
    # dependencies; the version is pinned for compatibility. PIP_CONSTRAINT keeps the installed
    # torch/torchvision, so pip cannot replace the conda-forge torch with a wheel.
    try:
        if run_pip_step(conda_path, "Cellpose", [CELLPOSE_INSTALL], need_conda_torch=True):
            print_success("Cellpose installed successfully (with GUI)")
            return True
        print_error("Failed to install Cellpose.")
        return False
    except (OSError, subprocess.SubprocessError) as e:
        print_error(f"Failed to install Cellpose: {e}")
        return False


def install_cellpose_sam(conda_path):
    """Install Cellpose-SAM (cellpose v4) into a sidecar environment.

    Cellpose v4 is a SAM ViT-L and cannot load the v3 models BEHAV3D ships, so the
    two versions cannot share an interpreter. The sidecar is a venv created with
    ``--system-site-packages`` inside the BEHAV3D environment: cellpose 4 shadows
    cellpose 3 there, while torch/numpy/scipy are reused rather than duplicated
    (~13 MB instead of ~4 GB). See behav3d/preprocessing/segmentation/cpsam_env.py.
    """
    print_step("Installing Cellpose-SAM (cellpose v4) into a sidecar environment...")

    run_prefix = get_conda_run_prefix(conda_path, ENV_NAME)
    try:
        cmd = (
            f'{run_prefix} python -c '
            f'"from behav3d.preprocessing.segmentation.cpsam_env import create_cpsam_env; '
            f'create_cpsam_env(progress_cb=print)"'
        )
        print_info(f"Running: {cmd}")
        run_command(cmd)
        print_success("Cellpose-SAM installed (your cellpose 3 install is untouched)")
        return True
    except subprocess.CalledProcessError as e:
        # Non-fatal: Cellpose-SAM is optional and the GUI can set it up on demand.
        print_error(f"Failed to install Cellpose-SAM: {e}")
        print_info("You can set it up later from the Cellpose-SAM segmentation panel.")
        return False


def install_convpaint(conda_path):
    """Install napari-convpaint"""
    print_step("Installing napari-convpaint (ConvPaint segmentation engine)...")
    try:
        if run_pip_step(conda_path, "ConvPaint", [CONVPAINT_REQ], need_conda_torch=True):
            print_success("napari-convpaint installed successfully")
            return True
        print_error("Failed to install napari-convpaint.")
        return False
    except (OSError, subprocess.SubprocessError) as e:
        print_error(f"Failed to install napari-convpaint: {e}")
        return False


# =============================================================================
# OPENCL BACKEND (for APOC / pyopencl)
# =============================================================================

def install_opencl_backend(conda_path):
    """Install platform-specific OpenCL ICD loader for APOC/pyopencl.
    
    - macOS : conda install -c conda-forge ocl_icd_wrapper_apple
    - Linux : conda install -c conda-forge ocl-icd-system
    - Windows: uses the OS built-in ICD loader — no extra package needed.
    """
    system = get_platform()
    
    if system not in ("Darwin", "Linux"):
        # Windows uses the system ICD loader automatically
        return True
    
    pkg_mgr = get_package_manager() or conda_path
    
    print_header("OPENCL BACKEND FOR APOC")
    
    if system == "Darwin":
        print_step("Installing macOS OpenCL ICD wrapper (required for APOC GPU classifier)...")
        cmd = f'"{pkg_mgr}" install -n {ENV_NAME} -c conda-forge ocl_icd_wrapper_apple -y'
        try:
            run_command(cmd, check=False)
            print_success("macOS OpenCL ICD wrapper installed (ocl_icd_wrapper_apple)")
        except Exception as e:
            print_warning(f"Could not install ocl_icd_wrapper_apple: {e}")
            print_info("APOC may still work if an OpenCL platform is already available.")
    
    elif system == "Linux":
        print_step("Installing Linux OpenCL ICD system loader (required for APOC GPU classifier)...")
        cmd = f'"{pkg_mgr}" install -n {ENV_NAME} -c conda-forge ocl-icd-system -y'
        try:
            run_command(cmd, check=False)
            print_success("Linux OpenCL ICD system loader installed (ocl-icd-system)")
        except Exception as e:
            print_warning(f"Could not install ocl-icd-system: {e}")
            print_info("APOC may still work if an OpenCL platform is already provided by your GPU driver.")
    
    return True

# =============================================================================
# BEHAV3D PACKAGE INSTALLATION
# =============================================================================

def find_project_root():
    """Find the BEHAV3D project root directory (where setup.py is located)."""
    script_dir = Path(__file__).parent.resolve()
    
    # Check if setup.py is in the same directory (old structure)
    if (script_dir / "setup.py").exists():
        return script_dir
    
    # Check parent directory (new structure with installation/ subfolder)
    parent_dir = script_dir.parent
    if (parent_dir / "setup.py").exists():
        return parent_dir
    
    # Check grandparent (in case of deeper nesting)
    grandparent_dir = parent_dir.parent
    if (grandparent_dir / "setup.py").exists():
        return grandparent_dir
    
    # Fallback to script directory
    print_warning(f"Could not find setup.py. Using script directory: {script_dir}")
    return script_dir

def install_behav3d_package(conda_path):
    """Install BEHAV3D package in development mode."""
    print_step("Installing BEHAV3D package...")
    project_root = find_project_root()

    # Verify setup.py exists
    if not (project_root / "setup.py").exists():
        print_warning(f"setup.py not found in {project_root}")
        print_info("Skipping BEHAV3D package installation.")
        return False

    try:
        if run_pip_step(conda_path, "BEHAV3D package", ["-e", str(project_root)], need_conda_torch=False):
            print_success("BEHAV3D package installed successfully")
            return True
        print_error("Failed to install BEHAV3D.")
        return False
    except (OSError, subprocess.SubprocessError) as e:
        print_error(f"Failed to install BEHAV3D: {e}")
        return False

# =============================================================================
# FREETYPE DLL FIX (Windows only)
# =============================================================================

def fix_freetype_windows(conda_path: str) -> None:
    """Copy freetype.dll as libfreetype.dll into the freetype-py package dir.

    On Windows, conda installs the FreeType C library as
    ``Library/bin/freetype.dll`` while ``freetype-py`` (the Python wrapper
    used by vispy/napari) looks for ``libfreetype.dll`` inside its own package
    directory.  The name mismatch means freetype-py never finds the DLL and
    any napari feature that renders text (scale bar, axes labels, etc.) crashes
    with ``RuntimeError: Freetype library not found``.

    This function copies the DLL under the expected name so both names resolve
    to the same binary.  It is a no-op on macOS/Linux (where the library is
    found via the standard system path).
    """
    if platform.system() != "Windows":
        return

    print_step("Applying Windows FreeType DLL fix...")

    # Locate the conda environment prefix.
    try:
        run_prefix = get_conda_run_prefix(conda_path, ENV_NAME)
        result = run_command(
            f'{run_prefix} python -c "import sys; print(sys.prefix)"',
            capture=True,
        )
        if not result:
            print_warning("Could not determine conda env prefix; skipping FreeType fix.")
            return
        env_prefix = Path(result.strip())
    except Exception as exc:
        print_warning(f"FreeType fix: could not find env prefix ({exc})")
        return

    src = env_prefix / "Library" / "bin" / "freetype.dll"
    if not src.exists():
        print_warning(f"FreeType fix: source DLL not found at {src}; skipping.")
        return

    # Destination: freetype-py package directory.
    dst = env_prefix / "Lib" / "site-packages" / "freetype" / "libfreetype.dll"
    if dst.exists():
        print_info(f"FreeType fix: {dst.name} already present — nothing to do.")
        return

    try:
        shutil.copy2(str(src), str(dst))
        print_success(f"FreeType fix applied: {src.name} → {dst}")
    except Exception as exc:
        print_warning(f"FreeType fix: could not copy DLL ({exc})")


def fix_icu_for_pyqt6_windows(conda_path: str) -> None:
    """Make PyQt6 importable on Windows conda environments (ICU DLL clash).

    conda-forge's ``icu`` package ships *unversioned* copies (``icuuc.dll``,
    ``icuin.dll``, ...) of its versioned libraries (``icuuc78.dll``, ...) in
    ``Library/bin``, and conda's Python puts that folder on the DLL search path
    ahead of System32. Qt6 binaries from PyPI (PyQt6 / PySide6) import the *bare*
    name ``icuuc.dll`` expecting Windows' built-in ICU; they get conda's full ICU,
    whose exports differ, and ``import PyQt6.QtCore`` fails with
    "DLL load failed ... The specified procedure could not be found" (WinError 127)
    - i.e. napari cannot start at all.

    Everything conda-built links against the *versioned* names, so the unversioned
    copies are moved into ``Library/bin/_icu_unversioned_disabled`` (not deleted).
    Only done when PyQt6 is installed and the versioned DLLs are present.
    No-op on macOS/Linux.
    """
    if platform.system() != "Windows":
        return

    try:
        run_prefix = get_conda_run_prefix(conda_path, ENV_NAME)
        result = run_command(
            f'{run_prefix} python -c "import sys; print(sys.prefix)"', capture=True,
        )
        if not result:
            return
        env_prefix = Path(result.strip().splitlines()[-1])
    except Exception as exc:
        print_warning(f"ICU fix: could not find env prefix ({exc})")
        return

    if not (env_prefix / "Lib" / "site-packages" / "PyQt6").exists():
        return  # PyQt5/PySide builds are not affected

    print_step("Applying Windows ICU DLL fix for PyQt6...")
    bin_dir = env_prefix / "Library" / "bin"
    disabled = bin_dir / "_icu_unversioned_disabled"
    moved = []
    for stem in ("icuuc", "icuin", "icuio", "icutu", "icudt", "icutest"):
        bare = bin_dir / f"{stem}.dll"
        # Only move an unversioned copy when a versioned sibling exists, so nothing
        # that actually needs the library can be left without it.
        has_versioned = any(bin_dir.glob(f"{stem}[0-9]*.dll"))
        if bare.exists() and has_versioned:
            try:
                disabled.mkdir(exist_ok=True)
                shutil.move(str(bare), str(disabled / bare.name))
                moved.append(bare.name)
            except Exception as exc:
                print_warning(f"ICU fix: could not move {bare.name} ({exc})")
    if moved:
        print_success(f"ICU fix applied: moved {', '.join(moved)} to {disabled.name}")
    else:
        print_info("ICU fix: nothing to do.")


# =============================================================================
# VERIFICATION
# =============================================================================

VERIFY_CHECKS = [   # (label, code run by the env's Python, hard failure in update mode)
    ("Python", "import sys; print(sys.version.split()[0])", False),
    ("NumPy", "import numpy; print(numpy.__version__)", False),
    ("PyTorch", "import torch; print('PyTorch', torch.__version__)", True),
    ("CUDA Available", "import torch; print('CUDA:', torch.cuda.is_available())", False),
    ("Cellpose", "from importlib.metadata import version; print('Cellpose', version('cellpose'))", False),
    ("ConvPaint", "from importlib.metadata import version; print('ConvPaint', version('napari-convpaint'))", False),
    ("Qt binding", "import qtpy; print(qtpy.API_NAME, qtpy.QT_VERSION)", False),
    ("Napari", "import napari; print('Napari', napari.__version__)", False),
    ("BEHAV3D Plugin", "from behav3d.napari._widget import BEHAV3DWidget; print('Plugin OK')", True),
]


def static_openmp_problems(omp, system):
    """OpenMP libraries under site-packages/torch whose realpath is not in the env's own lib
    folder ($PREFIX/lib; Windows $PREFIX\\Library\\bin). Pure."""
    lib_dir = os.path.normcase(os.path.normpath((omp or {}).get("lib_dir") or ""))
    bad = []
    for lib in (omp or {}).get("torch") or []:
        real = os.path.normcase(os.path.normpath(lib.get("realpath") or ""))
        if not lib_dir or os.path.dirname(real) != lib_dir:
            bad.append(lib.get("path") or real)
    return bad


def openmp_check_env(base=None):
    """Environment for the dynamic OpenMP check: hiding variables removed, Qt offscreen."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in OMP_HIDING_VARS}
    env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def run_openmp_check(py, mode="--clash", prefix=None):
    """Run installation/openmp_check.py with the env's Python. Returns (passed, summary line)."""
    if not OPENMP_CHECK.exists():
        return False, f"{OPENMP_CHECK.name} not found"
    res = run_argv([py, str(OPENMP_CHECK), mode], env=openmp_check_env(),
                   timeout=OPENMP_CHECK_TIMEOUT_S, prefix=prefix, cwd=str(INSTALL_DIR))
    if res.timed_out:
        return False, f"openmp_check {mode}: FAIL (no result after {OPENMP_CHECK_TIMEOUT_S} s)"
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.startswith("openmp_check")]
    summary = lines[-1] if lines else f"openmp_check {mode}: exit code {res.returncode}"
    return res.returncode == 0, summary


def verify_environment(conda_path, skip_behav3d=False, update_mode=True):
    """All verification checks. Returns {"ok", "hard_failures", "warnings"}.

    Hard failures (exit code 1 in update mode): PyTorch not importable, the BEHAV3D plugin not
    importable (a warning with skip_behav3d), and on macOS/Linux the static or dynamic OpenMP
    check. Everything else (pip check, duplicate copies, MPS/CUDA) is reported only. On Windows the
    OpenMP checks are reported only: PyTorch is still the pip wheel there (known, unchanged).
    update_mode=False (fresh install): conda packages shadowed by a pip copy are expected (the
    pip installs of Cellpose etc.) and shown as info, not as a warning.
    """
    system = get_platform()
    result = {"ok": True, "hard_failures": [], "warnings": []}
    prefix = env_prefix(conda_path)
    py = python_in_prefix(prefix) if prefix else None
    if not py or not Path(py).exists():
        print_error(f"Could not find the Python of environment '{ENV_NAME}'.")
        result["ok"] = False
        result["hard_failures"].append("environment Python not found")
        return result

    for label, code, hard in VERIFY_CHECKS:
        if label == "BEHAV3D Plugin" and skip_behav3d:
            hard = False
        res = run_argv([py, "-c", code], timeout=600, prefix=prefix, cwd=str(INSTALL_DIR))
        out = res.stdout.strip().splitlines()
        if res.returncode == 0 and out:
            print_success(f"{label}: {out[-1]}")
        else:
            print_warning(f"{label}: Not available or failed")
            result["ok"] = False
            if hard:
                result["hard_failures"].append(f"{label} cannot be imported")

    state = collect_env_state(conda_path, omp=True)
    if state is None:
        result["ok"] = False
        result["hard_failures"].append("environment check failed")
        return result
    known_windows = " (Windows: known, unchanged; PyTorch is still the pip wheel there)"

    torch_copies = state["dists"].get("torch") or []
    if torch_copies and system != "Windows":
        if torch_copies[0].get("installer") == "conda":
            print_success("PyTorch source: conda-forge")
        else:
            msg = (f"PyTorch source: installed by {torch_copies[0].get('installer') or 'unknown'}, "
                   f"not conda-forge; {UPDATE_HINT}")
            print_warning(msg)
            result["warnings"].append(msg)

    bad = static_openmp_problems(state.get("omp"), system)
    if bad:
        msg = ("OpenMP: PyTorch brings its own OpenMP library (" + ", ".join(bad) + "); "
               "scikit-learn and PyTorch then load two runtimes")
        if system == "Windows":
            print_info(msg + known_windows)
        else:
            print_error(msg + f"; {UPDATE_HINT}")
            result["hard_failures"].append("static OpenMP check")
    else:
        print_success("OpenMP (static): PyTorch uses the environment's OpenMP library")
    for lib in (state.get("omp") or {}).get("cvxopt") or []:
        print_info(f"OpenMP: btrack's cvxopt bundles {os.path.basename(lib['path'])} "
                   "(a known second runtime; reported only)")

    passed, summary = run_openmp_check(py, "--clash", prefix=prefix)
    if passed:
        print_success(f"OpenMP (dynamic): {summary}")
    elif system == "Windows":
        print_info(f"OpenMP (dynamic): {summary}{known_windows}")
    else:
        print_error(f"OpenMP (dynamic): {summary}; {UPDATE_HINT}")
        result["hard_failures"].append("dynamic OpenMP check")

    if system == "Darwin" and get_architecture() == "arm64":
        res = run_argv([py, "-c", "import torch; print(torch.backends.mps.is_available())"],
                       timeout=300, cwd=str(INSTALL_DIR))
        if res.stdout.strip().endswith("True"):
            print_success("Apple GPU (MPS): available")
        else:
            print_warning("Apple GPU (MPS): not available")
            result["warnings"].append("MPS not available")
    gpu = get_gpu_info()
    if gpu.get("nvidia_gpu"):
        res = run_argv([py, "-c", "import torch; print(torch.cuda.is_available())"], timeout=300,
                       prefix=prefix, cwd=str(INSTALL_DIR))
        if not res.stdout.strip().endswith("True"):
            print_warning("NVIDIA GPU found, but PyTorch cannot use CUDA")
            result["warnings"].append("CUDA not available")

    lines = pip_check_lines(py, prefix)
    if lines:
        print_info("pip check (report only):")
        for line in lines:
            print_info("  " + line)
    for msg in duplicate_warnings(state, include_shadowed=False):
        print_warning(msg)
        result["warnings"].append(msg)
    shadow = shadow_message(state)
    if shadow and update_mode:
        print_warning(shadow)
        result["warnings"].append(shadow)
    elif shadow:
        print_info(shadow + " (expected after a fresh install)")
    if result["hard_failures"]:
        result["ok"] = False
    return result


def pip_check_lines(py, prefix=None):
    res = run_argv([py, "-m", "pip", "check"], timeout=600, prefix=prefix, cwd=str(INSTALL_DIR))
    return [ln for ln in res.stdout.strip().splitlines() if ln and not ln.startswith("No broken")]


def verify_installation(conda_path):
    """Verify the installation. Returns True when every check passed."""
    print_step("Verifying installation...")
    return verify_environment(conda_path)["ok"]

# =============================================================================
# ENVIRONMENT CONFIG PERSISTENCE & NAPARI LAUNCH
# =============================================================================

def env_config_path():
    return find_project_root() / "napari" / ".config" / "behav3d_env.json"


def read_env_config(path=None):
    """The launcher config (napari/.config/behav3d_env.json) as a dict, or None."""
    try:
        data = json.loads(Path(path or env_config_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def launcher_config_action(existing, env_name, update_mode, set_launcher):
    """'write' or 'keep' for the launcher config. Pure.

    A full install / reinstall always writes it. An update writes it only when it is missing, or
    already names this environment, or --set-launcher is given: updating a second environment
    does not move the launcher away from the one the user starts.
    """
    if not update_mode or set_launcher:
        return "write"
    current = (existing or {}).get("env_name")
    return "write" if not current or current == env_name else "keep"


def launcher_keep_message(existing, env_name):
    return (f"The napari launcher still uses environment '{existing.get('env_name')}' (an update "
            f"does not change that). To start '{env_name}' from the launcher, run: python "
            f"installation/install_behav3d.py --update -n {env_name} --set-launcher")


def save_env_config(conda_path):
    """Save the package manager path and env name to napari/.config/behav3d_env.json."""
    project_root = find_project_root()
    napari_dir = project_root / "napari"
    conf_dir = napari_dir / ".config"
    conf_dir.mkdir(parents=True, exist_ok=True)
    
    # Use the best available package manager (same one used during install)
    pkg_mgr = get_package_manager()
    if not pkg_mgr:
        pkg_mgr = conda_path
    
    config_path = conf_dir / "behav3d_env.json"
    config = {
        "pkg_manager": str(pkg_mgr),
        "env_name": ENV_NAME,
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    print_success(f"Environment config saved to: {config_path}")
    print_info(f"  Package manager: {pkg_mgr}")
    print_info(f"  Environment name: {ENV_NAME}")

    # Make the platform launcher scripts executable so users can double-click them.
    # No-op on Windows (.bat files don't need an executable bit).
    if platform.system() != "Windows":
        for script_name in ("run_behav3d_linux.sh", "run_behav3d_macos.command"):
            script_path = napari_dir / script_name
            if script_path.exists():
                try:
                    current = script_path.stat().st_mode
                    os.chmod(script_path, current | 0o111)  # add +x for user/group/other
                    print_info(f"  Made executable: {script_path.name}")
                except Exception as e:
                    print_warning(f"  Could not chmod {script_path.name}: {e}")

    return config_path


def launch_napari(conda_path):
    """Launch napari with the BEHAV3D plugin in a new terminal window.

    We invoke the platform-specific launcher script (run_behav3d_*.{bat,command,sh})
    the same way a user would by double-clicking it. This guarantees a visible
    terminal window where pipeline log outputs are shown, matching the experience
    of launching from the napari/ folder. Falls back to a direct subprocess if
    the launcher script is missing.
    """
    project_root = find_project_root()
    napari_dir = project_root / "napari"
    system = platform.system()

    if system == "Windows":
        launcher = napari_dir / "run_behav3d_windows.bat"
    elif system == "Darwin":
        launcher = napari_dir / "run_behav3d_macos.command"
    else:
        launcher = napari_dir / "run_behav3d_linux.sh"

    # Ensure +x on Unix launcher scripts so 'open' / direct exec works.
    # If chmod fails (e.g. read-only filesystem) we'll fall back to invoking
    # the script through `bash <script>` which does not need the exec bit.
    chmod_ok = True
    if system in ("Darwin", "Linux") and launcher.exists():
        try:
            current = launcher.stat().st_mode
            os.chmod(launcher, current | 0o111)
        except Exception as e:
            chmod_ok = False
            print_warning(f"Could not make launcher executable ({e}); will run via bash instead.")

    if launcher.exists():
        print_info(f"Launching via: {launcher}")
        try:
            if system == "Windows":
                # os.startfile mimics double-clicking the .bat in Explorer:
                # Windows opens it in a new CMD window with stdout visible.
                os.startfile(str(launcher))
            elif system == "Darwin":
                if chmod_ok:
                    # 'open' a .command file launches it in Terminal.app by default.
                    subprocess.Popen(["open", str(launcher)])
                else:
                    # Fallback: ask Terminal.app to run the script through bash,
                    # which does not require the +x bit on the script file.
                    osa_script = (
                        f'tell application "Terminal" to do script '
                        f'"bash {shlex.quote(str(launcher))}"'
                    )
                    subprocess.Popen(["osascript", "-e", osa_script])
            else:
                # Try common Linux terminal emulators in order of preference.
                # Each tuple is (binary_name, args_before_command).
                # We always invoke via `bash <script>` so missing +x is not fatal.
                terminals = [
                    ("x-terminal-emulator", ["-e"]),
                    ("gnome-terminal", ["--"]),
                    ("konsole", ["-e"]),
                    ("xfce4-terminal", ["-e"]),
                    ("xterm", ["-e"]),
                ]

                launched = False
                for term, prefix_args in terminals:
                    if shutil.which(term):
                        subprocess.Popen(
                            [term, *prefix_args, "bash", str(launcher)],
                            start_new_session=True,
                        )
                        launched = True
                        break

                if not launched:
                    print_warning("No terminal emulator found on PATH.")
                    print_info(f"Please launch manually: bash {launcher}")
                    return

            print_success("Napari is starting with BEHAV3D plugin in a new terminal window...")
            print_info("Closing installation window...")
            sys.exit(0)
        except SystemExit:
            raise
        except Exception as e:
            print_error(f"Failed to launch napari via launcher script: {e}")
            print_info("Falling back to direct launch...")

    # ---------- Fallback: direct launch (launcher script missing or failed) ----------
    script_path = napari_dir / ".config" / "launch_napari.py"
    if not script_path.exists():
        print_warning(f"Startup script not found at {script_path}")
        print_info("Falling back to standard napari launch...")
        cmd = f'{get_conda_run_prefix(conda_path, ENV_NAME)} napari'
    else:
        run_prefix = get_conda_run_prefix(conda_path, ENV_NAME)
        # Use launcher mode (no --internal) so stdout is inherited and logs are visible.
        cmd = f'{run_prefix} python "{script_path}"'

    print_info(f"Running: {cmd}")
    try:
        kwargs = {}
        if system == "Windows":
            # Open in a new console window so logs are visible
            kwargs['creationflags'] = subprocess.CREATE_NEW_CONSOLE
        else:
            # Detach the process so it survives when we exit, but keep stdout/stderr
            # attached to the current terminal so the user can still see logs.
            kwargs['start_new_session'] = True

        subprocess.Popen(cmd, shell=True, **kwargs)
        print_success("Napari is starting with BEHAV3D plugin...")
        print_info("Closing installation window...")
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        print_error(f"Failed to launch napari: {e}")

# =============================================================================
# MAIN INSTALLATION FLOW
# =============================================================================

def print_system_info(gpu_info):
    """Print system information."""
    print_header("SYSTEM INFORMATION")
    print_info(f"Operating System: {get_platform()}")
    print_info(f"Architecture: {get_architecture()}")
    print_info(f"Python: {sys.version.split()[0]}")
    
    if gpu_info["nvidia_gpu"]:
        print_success(f"NVIDIA GPU: {gpu_info['nvidia_gpu_name']}")
    else:
        print_info("NVIDIA GPU: Not detected")
    
    if gpu_info["apple_silicon"]:
        print_success("Apple Silicon: Detected (MPS acceleration available)")
    
    print_info(f"Recommended backend: {gpu_info['recommended'].upper()}")

def build_parser():
    parser = argparse.ArgumentParser(
        description="BEHAV3D Installation Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python install_behav3d.py              # Full installation (env: behav3d)
  python install_behav3d.py -n myenv     # Install with custom environment name
  python install_behav3d.py --update     # Update an existing environment (only what is needed)
  python install_behav3d.py --dry-run    # Show what --update would change; change nothing
  python install_behav3d.py --cpu-only   # Force CPU-only installation
  python install_behav3d.py --pytorch-only  # Only install PyTorch/Cellpose
  python install_behav3d.py --check      # Check system info only
        """
    )
    parser.add_argument("-n", "--name", type=str, default=DEFAULT_ENV_NAME,
                       help=f"Name for the conda environment (default: {DEFAULT_ENV_NAME})")
    parser.add_argument("--cpu-only", action="store_true",
                       help="Force CPU-only installation (no CUDA)")
    parser.add_argument("--check", action="store_true",
                       help="Only check system information")
    parser.add_argument("--skip-behav3d", action="store_true",
                       help="Skip installing BEHAV3D package")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update", action="store_true",
                      help="Existing environment: install only what is missing, outdated or from "
                           "the wrong source (no prompt). Creates the environment if it is missing")
    mode.add_argument("--keep-existing", action="store_true",
                      help="Keep existing environment and only re-run the PyTorch/Cellpose/"
                           "ConvPaint steps (no prompt)")
    mode.add_argument("--reinstall", action="store_true",
                      help="Remove and reinstall environment if it exists (no prompt)")
    mode.add_argument("--pytorch-only", action="store_true",
                      help="Only install PyTorch and Cellpose (environment must exist)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Print what --update would do and change nothing. Exit code 2 when a "
                            "conda step would be skipped, its solve fails or the update is blocked")
    parser.add_argument("--set-launcher", action="store_true",
                       help="Update: also point the napari launcher at this environment when it "
                            "names another one (a full install always does)")
    parser.add_argument("--with-cellpose-sam", action="store_true",
                       help="Also install Cellpose-SAM (cellpose v4) into a sidecar env "
                            "(~13 MB; leaves the pinned cellpose 3 untouched)")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and (args.reinstall or args.keep_existing or args.pytorch_only):
        parser.error("--dry-run shows the update plan and cannot be combined with --reinstall, "
                     "--keep-existing or --pytorch-only")
    if args.dry_run:
        args.update = True
    return args


def existing_env_choice(response):
    """Menu answer -> 'update' | 'keep' | 'reinstall' | 'cancel'.
    Enter, None (EOF) and anything unrecognised choose Update."""
    return {"2": "keep", "3": "reinstall", "4": "cancel"}.get((response or "").strip(), "update")


def ask_existing_env_choice():
    print()
    print("Options:")
    print("  [1] Update: install only what is missing, outdated or from the wrong source (default)")
    print("  [2] Keep the environment, only re-run the PyTorch/Cellpose/ConvPaint steps")
    print("  [3] Remove and reinstall the environment (clean install)")
    print("  [4] Cancel installation")
    print()
    try:
        response = input("Choose an option [1/2/3/4] (Enter = 1): ")
    except EOFError:
        response = None
    except KeyboardInterrupt:
        print()
        return "cancel"
    return existing_env_choice(response)


def print_plan(plan):
    if plan.blockers:
        for b in plan.blockers:
            print_error(b)
    if not plan.actions:
        print_success("Nothing to update")
    for i, action in enumerate(plan.actions, 1):
        what = (" " + " ".join(action.specs)) if action.specs and action.kind != "behav3d" else ""
        print_info(f"[{i}] {action.label}:{what}")
        print_info(f"     why: {action.reason}")
    if plan.not_checked:
        print_info("Not checked (version rule not understood): " + ", ".join(plan.not_checked))
    for w in plan.warnings:
        print_warning(w)


def run_action(ctx, state, action, conda_path, gpu_info, args, torch_failed):
    """Carry out one planned update action. Returns True on success."""
    if action.kind in ("extras", "conda_install"):
        return conda_action(ctx, state, action.kind, action.specs, label=action.label)
    if action.kind == "torch":
        return _install_pytorch(conda_path, gpu_info, force_cpu=args.cpu_only, ctx=ctx)
    if action.kind == "pip_install":
        return run_pip_step(conda_path, action.label, action.specs, need_conda_torch=False)
    if action.kind in ("cellpose", "convpaint"):
        if torch_failed:
            print_warning(f"{action.label}: skipped, because the PyTorch step failed.")
            return False
        if action.kind == "cellpose":
            return install_cellpose(conda_path, gpu_info, force_cpu=args.cpu_only)
        return install_convpaint(conda_path)
    if action.kind == "behav3d":
        return install_behav3d_package(conda_path)
    return install_cellpose_sam(conda_path)


def run_update(conda_path, gpu_info, args):
    """Update an existing environment. Returns (exit code, ran_to_end)."""
    print_header("CHECKING THE ENVIRONMENT" if not args.dry_run else "UPDATE PLAN (DRY RUN)")
    try:
        deps = load_environment_yml()
    except OSError as exc:
        print_error(f"Could not read {ENV_FILE}: {exc}")
        return 1, False
    system = get_platform()
    project_root = find_project_root()
    state = collect_env_state(conda_path, deps, omp=False)
    if state is None:
        print_error(f"Could not check environment '{ENV_NAME}' (see the message above); nothing was "
                    "changed. If the environment is broken, run the installer again and choose "
                    "option 3 (clean install), or pass --reinstall.")
        return 1, False
    opts = {"skip_behav3d": args.skip_behav3d, "with_cellpose_sam": args.with_cellpose_sam}
    plan = plan_update(state, deps, system, gpu_info, args.cpu_only, project_root, opts)
    print_plan(plan)
    ctx = UpdateContext(conda_path, deps, dry_run=args.dry_run)

    if args.dry_run:
        problems = list(plan.blockers)
        for action in plan.actions:
            if action.kind in ("extras", "conda_install") or (action.kind == "torch" and system != "Windows"):
                print_step(f"Checking the conda solve for: {action.label}")
                if not conda_action(ctx, state, action.kind, action.specs, label=action.label):
                    problems.append(action.label)
        print_info("Dry run: nothing was changed.")
        if problems:
            print_warning("A real update would not do everything planned (blocked, skipped or failed "
                          "solve): " + "; ".join(problems) + ". Exit code 2.")
            return 2, False
        return 0, False
    if plan.blockers:
        return 1, False

    ok = True
    if plan.actions:
        write_snapshot(ctx, state)
        pip_check_before = set(pip_check_lines(state["python_exe"], state["prefix"]))
        clobber_before = set(clobber_overlap(state["prefix"], state["python_exe"]) or [])
        shadow_before = set(find_shadowed(state))
        torch_failed = False
        for action in plan.actions:
            print_header(action.label.upper())
            try:
                done = run_action(ctx, state, action, conda_path, gpu_info, args, torch_failed)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print_error(f"{action.label}: {exc}")
                done = False
            if action.kind == "torch":
                torch_failed = not done
            ok = ok and done
            state = collect_env_state(conda_path, deps, omp=False) or state   # later steps see it
        newly_shadowed = sorted(set(find_shadowed(state)) - shadow_before)
        if newly_shadowed:
            print_warning("Now shadowed by a pip copy (conda package still installed): "
                          + ", ".join(newly_shadowed))
        clobber_after = set(clobber_overlap(state["prefix"], state["python_exe"]) or [])
        new_overlap = sorted(clobber_after - clobber_before)
        if new_overlap:
            print_warning(f"{len(new_overlap)} new file(s) owned by both conda and pip, e.g. {new_overlap[0]}")
        new_pip_check = sorted(set(pip_check_lines(state["python_exe"], state["prefix"])) - pip_check_before)
        if new_pip_check:
            print_warning("New 'pip check' lines after the update:")
            for line in new_pip_check:
                print_info("  " + line)
        if ctx.recovery:
            print_error("Recovery commands (some packages could not be restored automatically):")
            for argv in ctx.recovery:
                print_info("  " + show_argv(argv))
    return (0 if ok else 1), True


def run_install_steps(conda_path, gpu_info, args):
    """The full-install / keep-existing chain: OpenCL, BLAS + nomkl, PyTorch, Cellpose,
    ConvPaint, the BEHAV3D package and optional Cellpose-SAM. Returns 0, or 1 on a fatal step."""
    # Install OpenCL backend for APOC (platform-specific)
    install_opencl_backend(conda_path)
    
    # Install nomkl to prevent OpenMP conflicts between conda MKL and PyTorch
    # This must be done BEFORE installing PyTorch
    # First, switch igraph's BLAS dependency from MKL to OpenBLAS to avoid conflict:
    #   igraph requires blas==2.305 mkl, but nomkl requires blas * openblas
    print_header("OPENMP CONFLICT PREVENTION")
    try:
        pkg_mgr = get_package_manager()
        if not pkg_mgr:
            pkg_mgr = conda_path
        
        # Step 1: Switch BLAS backend to openblas (resolves igraph/nomkl conflict)
        print_step("Switching BLAS backend to OpenBLAS (fixes igraph/nomkl conflict)...")
        cmd = f'"{pkg_mgr}" install -n {ENV_NAME} -c conda-forge igraph "blas=*=openblas" -y'
        run_command(cmd)
        print_success("BLAS backend switched to OpenBLAS")
        
        # Step 2: Install nomkl (now compatible since BLAS is openblas)
        print_step("Installing nomkl to prevent MKL/OpenMP conflicts...")
        cmd = f'"{pkg_mgr}" install -n {ENV_NAME} nomkl -y'
        run_command(cmd)
        print_success("nomkl installed - OpenMP conflicts prevented")
    except:
        print_warning("Could not install nomkl - you may see OpenMP warnings")
    
    # Install PyTorch FIRST with correct backend (CUDA/MPS/CPU)
    # This ensures Cellpose uses the existing PyTorch instead of installing CPU version
    print_header("PYTORCH INSTALLATION")
    if not install_pytorch(conda_path, gpu_info, force_cpu=args.cpu_only):
        print_error("Failed to install PyTorch.")
        return 1
    
    # Install Cellpose (will use existing PyTorch)
    print_header("CELLPOSE INSTALLATION")
    if not install_cellpose(conda_path, gpu_info, force_cpu=args.cpu_only):
        print_error("Failed to install Cellpose.")
        return 1
    
    # Install napari-convpaint (uses existing PyTorch and Cellpose)
    print_header("CONVPAINT INSTALLATION")
    if not install_convpaint(conda_path):
        print_warning("napari-convpaint installation failed (ConvPaint engine will be disabled)")
    
    # Install BEHAV3D package (includes napari plugin via setup.py entry points)
    if not args.skip_behav3d and not args.pytorch_only:
        print_header("BEHAV3D PACKAGE INSTALLATION")
        if not install_behav3d_package(conda_path):
            print_warning("BEHAV3D package installation failed (non-critical)")
        else:
            # Verify the napari plugin was registered (using npe2 discovery)
            print_step("Verifying napari plugin registration...")
            run_prefix = get_conda_run_prefix(conda_path, ENV_NAME)
            try:
                # Check 1: Import the widget class
                cmd_import = f'{run_prefix} python -c "from behav3d.napari._widget import BEHAV3DWidget"'
                run_command(cmd_import, capture=True)
                
                # Check 2: Check npe2 manifest discovery
                cmd_npe2 = f'{run_prefix} python -c "import npe2; pm=npe2.PluginManager.instance(); pm.discover(); found=\'behav3d\' in pm._manifests; print(\'FOUND\' if found else \'NOT_FOUND\')"'
                result = run_command(cmd_npe2, capture=True)
                
                if result and "FOUND" in result:
                    print_success("BEHAV3D napari plugin installed and registered successfully")
                else:
                    print_warning("Plugin package installed, but npe2 did not discover the manifest. 'pip install -e .' might need to be run again manually.")
            except Exception as e:
                print_warning(f"Plugin verification warning: {e}")

    # Optional: Cellpose-SAM sidecar. Must come after the BEHAV3D package install,
    # because it is driven through behav3d.preprocessing.segmentation.cpsam_env.
    if args.with_cellpose_sam:
        print_header("CELLPOSE-SAM INSTALLATION")
        install_cellpose_sam(conda_path)

    return 0


def line_buffer_output(streams=None):
    """Flush every line, so our messages and the subprocesses' output stay in order in a tee'd
    log. Streams without reconfigure() (or that refuse it) are left as they are."""
    for stream in (sys.stdout, sys.stderr) if streams is None else streams:
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(line_buffering=True)
        except (AttributeError, ValueError, OSError):
            pass


def main():
    global ENV_NAME

    args = parse_args()
    line_buffer_output()

    # Set global environment name from args
    ENV_NAME = args.name
    
    print_header("BEHAV3D INSTALLER")
    print("Cross-platform installation for Windows, macOS, and Linux")
    print("="*60)
    
    # Get GPU info
    gpu_info = get_gpu_info()
    print_system_info(gpu_info)
    
    if args.check:
        return 0
    
    # Find or install conda
    print_header("CONDA SETUP")
    conda_path = find_conda()
    
    if conda_path:
        pkg_name = Path(conda_path).stem
        print_success(f"Package manager found: {pkg_name} ({conda_path})")
        
        # Check if mamba is available (preferred for speed)
        mamba_path = shutil.which("mamba")
        if mamba_path and "mamba" not in conda_path.lower():
            print_info(f"Mamba detected - will use mamba for faster operations")
        elif "micromamba" in conda_path.lower():
            print_info(f"Using micromamba (lightweight conda alternative)")
    else:
        print_warning("Conda not found on system")
        response = input("\nWould you like to install Miniforge (lightweight conda alternative)? [Y/n]: ")
        if response.lower() != 'n':
            conda_path = install_miniforge()
            if not conda_path:
                print_error("Failed to install Miniforge. Please install manually.")
                print_info("Visit: https://miniforge.github.io/miniforge/")
                return 1
            print_warning("Please restart your terminal and run this script again.")
            print_info("The miniforge installation needs a shell restart to take effect.")
            return 0
        else:
            print_error("Conda/Miniforge is required for BEHAV3D installation.")
            return 1

    # Windows: avoid the 260-character path limit during package extraction
    if not args.dry_run and not check_windows_long_paths():
        return 0

    # Check if environment exists
    env_exists = check_env_exists(conda_path, ENV_NAME)

    print_header("ENVIRONMENT SETUP")
    print_info(f"Environment name: {ENV_NAME}")

    if args.dry_run:
        # Read-only: no removal, creation, cache cleaning, config, verification or launch.
        if not env_exists:
            print_info(f"Environment '{ENV_NAME}' does not exist: would create it from "
                       f"{ENV_FILE.name} (full installation).")
            return 0
        code, _ = run_update(conda_path, gpu_info, args)
        existing = read_env_config()
        if launcher_config_action(existing, ENV_NAME, True, args.set_launcher) == "keep":
            print_info(launcher_keep_message(existing, ENV_NAME))
        else:
            print_info(f"A real update would point the napari launcher at '{ENV_NAME}'.")
        return code

    choice = "create"
    if args.pytorch_only:
        if not env_exists:
            print_error(f"Environment '{ENV_NAME}' does not exist. Run full installation first.")
            return 1
        print_info(f"Environment '{ENV_NAME}' found. Installing PyTorch and Cellpose only.")
        choice = "keep"
    elif env_exists:
        print_warning(f"Environment '{ENV_NAME}' already exists.")
        if args.reinstall:
            choice = "reinstall"
        elif args.keep_existing:
            choice = "keep"
        elif args.update:
            choice = "update"
        else:
            choice = ask_existing_env_choice()
        if choice == "cancel":
            print_info("Installation cancelled by user.")
            return 0
        if choice == "reinstall":
            print_step("Removing existing environment...")
            pkg_mgr = get_package_manager()
            if not pkg_mgr:
                pkg_mgr = conda_path
            run_command(f'"{pkg_mgr}" env remove -n {ENV_NAME} -y')
        elif choice == "keep":
            print_info("Keeping existing environment. Will re-run the PyTorch/Cellpose/ConvPaint steps.")
        else:
            print_info("Updating the existing environment (only what is needed).")

    if choice in ("create", "reinstall"):
        if not create_conda_environment(conda_path):
            print_error("Failed to create conda environment.")
            return 1

    exit_code = 0
    if choice == "update":
        exit_code, ran_to_end = run_update(conda_path, gpu_info, args)
        if not ran_to_end:     # refused, blocked or the environment could not be read
            return exit_code
    else:
        code = run_install_steps(conda_path, gpu_info, args)
        if code:
            return code

    # Fix FreeType DLL name mismatch on Windows
    print_header("PLATFORM FIXES")
    fix_freetype_windows(conda_path)
    fix_icu_for_pyqt6_windows(conda_path)

    # Verify installation
    print_header("VERIFICATION")
    print_step("Verifying installation...")
    verification = verify_environment(conda_path, skip_behav3d=args.skip_behav3d,
                                      update_mode=(choice == "update"))
    if choice == "update" and verification["hard_failures"]:
        print_error("Verification failed: " + "; ".join(verification["hard_failures"]))
        exit_code = 1
    
    # Save environment config for launchers
    print_header("LAUNCHER CONFIGURATION")
    existing = read_env_config()
    launcher_kept = launcher_config_action(existing, ENV_NAME, choice == "update",
                                           args.set_launcher) == "keep"
    if launcher_kept:
        print_info(launcher_keep_message(existing, ENV_NAME))
    else:
        save_env_config(conda_path)
    
    project_root = find_project_root()
    napari_dir = project_root / "napari"
    
    # Final message
    print_header("UPDATE COMPLETE" if choice == "update" else "INSTALLATION COMPLETE")
    if choice == "update":
        if exit_code:
            print_warning("The update finished with problems; see the messages above.")
        else:
            print_success("The BEHAV3D environment is up to date.")
    else:
        print_success("BEHAV3D has been installed successfully!")
    print()
    
    # Show launcher info
    if get_platform() == "Windows":
        launcher = napari_dir / "run_behav3d_windows.bat"
    elif get_platform() == "Darwin":
        launcher = napari_dir / "run_behav3d_macos.command"
    else:
        launcher = napari_dir / "run_behav3d_linux.sh"
    
    if launcher_kept:
        print(f"  Napari launcher:  {launcher} (starts '{existing.get('env_name')}')")
    else:
        print(f"  Napari launcher:  {launcher}")
    print(f"  Manual command:   conda activate {ENV_NAME} && napari")
    print()
    if launcher_kept:      # the launcher would start the other environment
        return exit_code

    # Offer options
    print("Would you like to launch napari now?")
    print("  [1] Yes")
    print("  [2] No")
    print()
    
    try:
        response = input("Choose [1/2]: ").strip()
        if response == '1':
            print()
            launch_napari(conda_path)
        else:
            print()
            print_header("ALTERNATIVES")
            print("To open the Jupyter Notebook interface:")
            print(f"  conda activate {ENV_NAME}")
            print("  jupyter notebook")
            print()
            print("To launch napari later:")
            print(f"  Double-click: {launcher}")
            print()
            
    except (EOFError, KeyboardInterrupt):
        pass

    return exit_code

if __name__ == "__main__":
    sys.exit(main())
