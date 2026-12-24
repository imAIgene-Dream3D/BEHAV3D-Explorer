# BEHAV3D Installation Guide

This folder contains all the necessary files to install BEHAV3D and its dependencies.

## 📁 Files Overview

| File | Description |
|------|-------------|
| `install_behav3d.py` | Main Python installation script (cross-platform) |
| `install_behav3d_windows.bat` | Windows batch wrapper (double-click to run) |
| `install_behav3d_linux.sh` | macOS/Linux shell wrapper |
| `install_behav3d_macOS.command` | macOS double-click launcher |
| `openmp_check.py` | Checks that scikit-learn and PyTorch share one OpenMP library (run with the environment's Python) |
| `environment.yml` | Conda environment specification |
| `requirements.txt` | Pip requirements (alternative to conda) |

## 🚀 Quick Start

### Windows
**Option 1 (Recommended):** Double-click `install_behav3d_windows.bat`

**Option 2:** Open Command Prompt and run:
```cmd
cd path\to\BEHAV3D\installation
python install_behav3d.py
```

### macOS
**Option 1:** Double-click `install_behav3d_macOS.command`

**Option 2:** Open Terminal and run:
```bash
cd path/to/BEHAV3D/installation
chmod +x install_behav3d_linux.sh
./install_behav3d.sh
```

### Linux
```bash
cd path/to/BEHAV3D/installation
chmod +x install_behav3d_linux.sh
./install_behav3d.sh
```

## ⚙️ Installation Options

The installer supports several command-line options:

| Option | Description |
|--------|-------------|
| `-n NAME` | Set custom environment name (default: `behav3d`) |
| `--cpu-only` | Force CPU-only installation (no GPU support) |
| `--update` | Existing environment: install only what is missing, outdated or from the wrong source (creates the environment if it does not exist) |
| `--dry-run` | Show the update plan, and change nothing. Exit code 2 when the update would leave a step out, or a trial solve fails |
| `--set-launcher` | With `--update`: also make the napari launcher open this environment (see below) |
| `--reinstall` | Remove and reinstall if environment already exists |
| `--keep-existing` | Keep existing environment, only re-run the PyTorch/Cellpose/ConvPaint steps |
| `--pytorch-only` | Only install PyTorch/Cellpose (assumes env exists) |
| `--check` | Check system information without installing |

`--update`, `--keep-existing`, `--reinstall` and `--pytorch-only` cannot be combined. `--dry-run` shows the update plan and cannot be combined with `--reinstall`, `--keep-existing` or `--pytorch-only`.

### Examples

```bash
# Full installation with default settings
python install_behav3d.py

# Install with custom environment name
python install_behav3d.py -n my_behav3d_env

# Force CPU-only installation
python install_behav3d.py --cpu-only

# Check system info (CUDA, GPU, etc.)
python install_behav3d.py --check

# See what an update would change (changes nothing)
python install_behav3d.py --dry-run

# Update an existing environment
python install_behav3d.py --update

# Reinstall from scratch
python install_behav3d.py --reinstall
```

## 🔄 Updating an Existing Environment

When the environment already exists, the installer asks what to do:

```
[1] Update: install only what is missing, outdated or from the wrong source (default)
[2] Keep the environment, only re-run the PyTorch/Cellpose/ConvPaint steps
[3] Remove and reinstall the environment (clean install)
[4] Cancel installation
```

Pressing Enter chooses **Update**. The update:

- compares the environment with `environment.yml` and installs only the packages that are missing or too old;
- moves PyTorch to the conda-forge build on macOS and Linux if it came from pip (see below);
- reinstalls Cellpose, ConvPaint or the BEHAV3D package only when they are missing or point at another folder;
- checks every change with a trial run first, and leaves a step out (with a message) if it would change Python, move NumPy outside the supported range, switch away from OpenBLAS, or break a package that depends on the one being changed, or if that check cannot run;
- saves a list of what was installed before it starts, in `behav3d_update_backups` inside the environment folder (a reinstall deletes it). The package copies it downloads to undo a step are deleted once that step has worked;
- leaves the napari launcher on the environment it already opens. If the launcher opens another environment, the update says so; add `--set-launcher` to make it open the updated one. A full install always sets the launcher;
- prints **Nothing to update** when everything is in place, and ends with the checks below, unless the update is blocked or the environment cannot be read (exit code 1, nothing changed).

The update does not remove packages you added yourself. For example, `--cpu-only` on an environment that has the CUDA build of PyTorch leaves the CUDA libraries in place; use `--reinstall` for a clean CPU-only environment.

Use `--dry-run` to see the plan first. It only reads the environment (it asks the conda-forge server for a trial solve) and changes nothing. It ends with exit code 0 when the update would do everything it plans, and 2 when it would leave a step out or a trial solve fails.

If the update warns about **more than one installed copy** of a package, or a conda package **shadowed by a pip copy**, nothing is wrong right now: Python uses the first copy. The installer leaves these alone, because some are intentional. To clean one up, run `python -m pip uninstall <name>` in the environment until one copy is left, then run the update again.

### Why PyTorch comes from conda-forge (macOS and Linux)

BEHAV3D uses scikit-learn (cell classification, clustering, HMM) and PyTorch (Cellpose, ConvPaint) in the same napari session. Both use OpenMP for multithreading. The pip PyTorch package brings its own copy of OpenMP, while scikit-learn uses the environment's copy, and two copies in one program can crash or freeze napari. The conda-forge PyTorch uses the environment's copy: PyTorch and scikit-learn then share one copy.

On Linux the installer picks the CUDA build when an NVIDIA GPU is found and its driver supports CUDA 12 or newer, and the CPU build otherwise. You can set `CONDA_OVERRIDE_CUDA` (for example `12.8`) to choose the CUDA version yourself, or set it to empty for the CPU build. On macOS the build includes Apple GPU (MPS) support.

**Windows is unchanged:** PyTorch still comes from pip there, because conda-forge's Windows PyTorch needs Intel MKL, which this setup leaves out. The OpenMP check below is reported on Windows but does not count as a failure.

### Checks at the end

After an install or update, the installer checks that PyTorch, napari and the BEHAV3D plugin load, and runs `openmp_check.py`: a short test that uses scikit-learn and PyTorch together with several threads. In update mode, the update reports a failure (exit code 1) if PyTorch or the plugin does not load (with `--skip-behav3d` the plugin is only a warning), or (macOS/Linux) the OpenMP check fails. `pip check` and duplicate copies are reported only. After a fresh install, conda packages shadowed by a pip copy are expected (Cellpose and the other pip packages bring their own) and are shown as information.

## 📋 Requirements

- **Python**: 3.12 (recommended)
- **Miniforge** (recommended, includes `mamba`) or Conda/Miniconda
- **CUDA**: an NVIDIA driver that supports CUDA 12 or newer (optional, for GPU acceleration)

### Package Manager Priority

The installer automatically detects and prefers the fastest available package manager:

1. **mamba** (fastest, included with Miniforge/Mambaforge)
2. **micromamba** (lightweight standalone alternative)
3. **conda** (fallback)

> All `mamba` commands can be replaced with `conda` if using Miniconda/Anaconda.

### Supported Platforms
- ✅ Windows 10/11 (x64)
- ✅ macOS (Intel and Apple Silicon)
- ✅ Linux (x64)

## 🔧 Manual Installation

If the automatic installer doesn't work, you can install manually:

### Using Mamba/Conda (Recommended)
```bash
# Create environment from file (use mamba for speed, or conda)
mamba env create -f environment.yml

# Activate environment
mamba activate behav3d

# Install PyTorch (conda-forge on macOS/Linux; CUDA build if a GPU is available)
python install_behav3d.py --pytorch-only

# Note: If installing PyTorch/Cellpose manually without the installer script,
# take PyTorch from conda-forge on macOS/Linux (not pip):
# mamba install -c conda-forge pytorch torchvision nomkl "blas=*=openblas"
#   Linux: add "pytorch=*=cuda*" for the CUDA build or "pytorch=*=cpu*" for CPU only
# pip install "cellpose[gui]==3.1.1.2" napari-convpaint
```

### Using Pip
```bash
# Create virtual environment
python -m venv behav3d_env

# Activate environment
# Windows:
behav3d_env\Scripts\activate
# macOS/Linux:
source behav3d_env/bin/activate

# Install PyTorch first (with CUDA if available)
# See https://pytorch.org/get-started/locally/ for the correct command
# Note: on macOS/Linux, pip PyTorch next to scikit-learn can crash or freeze napari
# (two OpenMP copies, see "Why PyTorch comes from conda-forge"); prefer the conda route.

# Install requirements
pip install -r requirements.txt

# Install ConvPaint
pip install napari-convpaint
```

## 🎯 What Gets Installed

The installer sets up:

1. **Core Scientific Computing**: NumPy, Pandas, SciPy, Dask
2. **Visualization**: Matplotlib, Seaborn, Plotly
3. **Image Processing**: scikit-image, tifffile, imageio, Pillow
4. **Deep Learning**: PyTorch (conda-forge on macOS/Linux, pip on Windows; with CUDA if available), Cellpose
5. **Tracking**: TrackPy, LapTrack solver
6. **Napari**: For visualization and interaction
7. **Jupyter**: Notebook support

## ❓ Troubleshooting

### CUDA/GPU Not Detected
1. Ensure NVIDIA drivers are installed
2. Run `python install_behav3d.py --check` to see detected hardware
3. Try reinstalling with `--reinstall` flag

### Conda Not Found
The installer will automatically download and install Miniforge if conda is not found.

### Environment Already Exists
Use one of these options:
- `--update` to install only what is missing or outdated (the menu's default)
- `--reinstall` to remove and recreate
- `--keep-existing` to only re-run the PyTorch/Cellpose/ConvPaint steps
- `-n new_name` to create with a different name

### Import Errors After Installation
```bash
mamba activate behav3d
pip install --upgrade behav3d
```

### OpenMP/MKL Conflicts (nomkl fails to install)
If you see `LibMambaUnsatisfiableError` when installing `nomkl` (because `igraph` requires `blas==mkl`):
```bash
# Switch BLAS backend to openblas first
mamba install -c conda-forge igraph "blas=*=openblas"
# Then install nomkl
mamba install nomkl
```
The automated installer handles this automatically.

### napari crashes or freezes after using a classifier and Cellpose/ConvPaint
On macOS and Linux this is the two-OpenMP-copies problem described in "Why PyTorch comes from conda-forge". Run the installer with `--update` (or choose **Update** in the menu): it replaces the pip PyTorch with the conda-forge build. To check an environment yourself, activate it and run this from the `installation` folder:
```bash
python openmp_check.py --clash
```
It prints one line ending in PASS or FAIL.

### "btrack's cvxopt bundles ..." in the checks
The checks may list an OpenMP library that comes with cvxopt (installed with btrack, used for tracking). This is a known second copy and is only reported; it does not count as a failure and needs no action.

### "refused, because PyTorch does not come from conda-forge"
Cellpose and ConvPaint are only installed on top of the conda-forge PyTorch on macOS/Linux, so pip cannot bring back the problem above. Run the update first.

### Windows: "extraction failed" / "remove_all: The directory is not empty"
mamba 2.x unpacks packages into a deep cache folder (`pkgs\https\conda.anaconda.org\conda-forge\...`), and some files end up longer than Windows' 260-character path limit, which is on by default. On Windows the installer checks this first and offers to turn on long path support (asks for administrator permission). If you skip that, it uses `conda` instead, which keeps the shorter cache layout. To do it by hand, run in an administrator terminal:
```bash
reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```
Then delete the half-extracted cache (a normal delete fails on the long paths) and rerun the installer:
```bash
rmdir /s /q "\\?\%USERPROFILE%\miniforge3\pkgs\https"
```

## 📞 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Run `python install_behav3d.py --check` and include the output
3. Open an issue on the BEHAV3D GitHub repository
