"""The APOC page runs on the GPU unless the CPU is forced or there is no GPU.

Fake OpenCL devices behind the real pyclesperanto device selection, so no
GPU (or CPU runtime) is needed.
"""
import types

import pytest

cl = pytest.importorskip("pyopencl")
cle = pytest.importorskip("pyclesperanto_prototype")
pytest.importorskip("apoc")

GB = 1024 ** 3


class _Device:
    def __init__(self, name, type_, memory=8 * GB, unified=False):
        self.name = name
        self.type = type_
        self.global_mem_size = memory
        self.host_unified_memory = unified

    def get_info(self, info):
        assert info == cl.device_info.GLOBAL_MEM_SIZE
        return self.global_mem_size


CPU = _Device("Intel(R) Xeon(R) W-2245", cl.device_type.CPU, 64 * GB, unified=True)
NAMED_CPU = _Device("cpu", cl.device_type.CPU, 64 * GB, unified=True)
DISCRETE = _Device("NVIDIA RTX 4070", cl.device_type.GPU, 8 * GB)
INTEGRATED = _Device("Intel(R) UHD Graphics", cl.device_type.GPU, 32 * GB, unified=True)


@pytest.fixture
def make_page(tmp_path, monkeypatch):
    """Build the real APOC page on a computer with the given devices."""
    from napari.components import ViewerModel
    from qtpy.QtWidgets import QApplication
    from pyclesperanto_prototype._tier0._device import _current_device
    from behav3d.napari._segmentation import APOCWidget

    app = QApplication.instance() or QApplication([])
    # Restored afterwards, so later GPU tests keep their own device.
    monkeypatch.setattr(_current_device, "_instance", None)
    monkeypatch.setattr(cl, "Context", lambda devices: types.SimpleNamespace(reference_count=1))
    monkeypatch.setattr(cl, "CommandQueue", lambda context: None)

    def _make(devices, **pixel_classifier):
        platform = types.SimpleNamespace(name="fake", get_devices=lambda: list(devices))
        monkeypatch.setattr(cl, "get_platforms", lambda: [platform])
        loader = types.SimpleNamespace(
            metadata=None, output_dir=str(tmp_path),
            behav3d_parameters={"apoc": {}, "pixel_classifier": dict(pixel_classifier)})
        page = APOCWidget(ViewerModel(), loader, log_callback=lambda *_: None)
        page.logged = []
        page.log = page.logged.append
        page.app = app
        return page

    return _make


def _listed(page):
    return [page.combo_gpu_device.itemText(i) for i in range(page.combo_gpu_device.count())]


def _saved(page):
    return page.metadata_loader.behav3d_parameters["pixel_classifier"]


@pytest.mark.parametrize("saved", [{}, {"gpu_device_name": "cpu"}])
def test_gpu_is_the_default_and_the_cpu_is_not_listed(make_page, saved):
    page = make_page([NAMED_CPU, DISCRETE], **saved)
    assert _listed(page) == [DISCRETE.name]
    assert cle.get_device().name == DISCRETE.name
    assert not page.btn_force_cpu.isChecked() and page.btn_force_cpu.isEnabled()
    assert page.lbl_no_gpu.isHidden()


def test_discrete_gpu_first_and_saved_gpu_restored(make_page):
    devices = [CPU, INTEGRATED, DISCRETE]
    page = make_page(devices)
    assert _listed(page) == [DISCRETE.name, INTEGRATED.name]
    assert cle.get_device().name == DISCRETE.name

    page = make_page(devices, gpu_device_name=INTEGRATED.name)
    assert page.combo_gpu_device.currentText() == INTEGRATED.name
    assert cle.get_device().name == INTEGRATED.name


def test_without_a_gpu_the_cpu_is_forced_with_a_warning(make_page):
    page = make_page([CPU], gpu_device_name=DISCRETE.name, force_cpu=False)
    assert page.btn_force_cpu.isChecked() and not page.btn_force_cpu.isEnabled()
    assert not page.combo_gpu_device.isEnabled()
    assert not page.lbl_no_gpu.isHidden() and "No GPU detected" in page.lbl_no_gpu.text()
    assert cle.get_device().name == CPU.name

    # The automatic tick is not a choice: the project uses its GPU again elsewhere.
    page._save_apoc_params_to_yaml()
    assert _saved(page)["force_cpu"] is False
    assert _saved(page)["gpu_device_name"] == DISCRETE.name


def test_force_cpu_picks_the_cpu_by_type_and_unticking_returns_to_the_gpu(make_page):
    page = make_page([CPU, DISCRETE])
    page.btn_force_cpu.setChecked(True)
    assert cle.get_device().name == CPU.name  # no "CPU" in this name
    assert not page.combo_gpu_device.isEnabled()
    assert _saved(page)["force_cpu"] is True

    page.btn_force_cpu.setChecked(False)
    assert cle.get_device().name == DISCRETE.name
    assert page.combo_gpu_device.isEnabled()


def test_force_cpu_without_a_cpu_runtime_warns_and_uses_the_gpu(make_page):
    page = make_page([DISCRETE])
    page.btn_force_cpu.setChecked(True)
    assert cle.get_device().name == DISCRETE.name
    assert any("CPU driver missing" in line for line in page.logged)


@pytest.mark.parametrize("devices, step_forces_cpu, expected", [
    ([CPU], False, CPU),
    ([CPU, DISCRETE], False, DISCRETE),
    ([CPU, DISCRETE], True, CPU),
])
def test_queued_step_keeps_the_cpu_forced_without_a_gpu(
        make_page, monkeypatch, devices, step_forces_cpu, expected):
    from behav3d.napari import _queue_runners

    runner = next(c for c in vars(_queue_runners).values()
                  if isinstance(c, type) and "_run_apoc_segment" in vars(c))
    page = make_page(devices)
    monkeypatch.setattr(page, "_on_run_segmentation", lambda *a, **k: None)
    owner = types.SimpleNamespace(segmentation_tab=types.SimpleNamespace(apoc_page=page))
    step = types.SimpleNamespace(params={"gpu_device_name": "", "force_cpu": step_forces_cpu})
    runner._run_apoc_segment(owner, step, False, {})
    assert page.btn_force_cpu.isChecked() is (expected is CPU)
    assert cle.get_device().name == expected.name
