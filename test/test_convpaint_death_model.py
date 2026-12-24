"""Unit tests for the ConvPaint death model settings and per-Z output shapes.

Synthetic arrays only. ``build_death_model`` is tested with a real
``ConvpaintModel("gaussian")`` (no network download, no GPU); the per-Z
helpers are tested with a fake model that returns fixed shapes.
"""

import numpy as np
import pytest

from behav3d.preprocessing.segmentation.convpaint_postprocess import (
    predict_probas_per_z,
    segment_per_z,
)


# ---------------------------------------------------------------------------
# build_death_model
# ---------------------------------------------------------------------------

@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("main_mode", ["single", "multi", "rgb"])
def test_build_death_model_copies_settings_in_multi_mode(main_mode):
    napari_convpaint = pytest.importorskip("napari_convpaint")
    from behav3d.preprocessing.segmentation.convpaint_train import build_death_model

    main = napari_convpaint.ConvpaintModel("gaussian")
    main.set_params(
        channel_mode=main_mode, normalize=3, clf_iterations=7,
        clf_learning_rate=0.05, clf_depth=4, image_downsample=2,
    )
    death = build_death_model(main)

    mp, dp = main.get_params(), death.get_params()
    assert dp.channel_mode == "multi"
    for key in ("normalize", "clf_iterations", "clf_learning_rate", "clf_depth",
                "image_downsample", "fe_name", "fe_layers"):
        assert getattr(dp, key) == getattr(mp, key), key
    assert dp.classifier is None
    # The main model itself is not changed.
    assert main.get_params().channel_mode == main_mode
    assert death is not main


# ---------------------------------------------------------------------------
# segment_per_z / predict_probas_per_z
# ---------------------------------------------------------------------------

class _FakeModel:
    """Returns arrays of a fixed shape per call (as a ConvpaintModel would)."""

    def __init__(self, seg_shape=None, proba_shape=None):
        self.seg_shape = seg_shape
        self.proba_shape = proba_shape
        self.calls = []

    def segment(self, img, fe_use_device=None):
        self.calls.append(np.asarray(img).shape)
        return np.full(self.seg_shape, 2, dtype=np.uint8)

    def predict_probas(self, img, fe_use_device=None):
        self.calls.append(np.asarray(img).shape)
        return np.full(self.proba_shape, 0.5, dtype=np.float32)


C, Z, Y, X, N = 2, 4, 6, 5, 3


@pytest.mark.parametrize("slice_shape", [(Y, X), (1, Y, X)])
def test_segment_per_z_stacks_to_zyx(slice_shape):
    """(1,Y,X) per slice is what a "single" model returns: red on old code."""
    model = _FakeModel(seg_shape=slice_shape)
    out = segment_per_z(model, np.zeros((C, Z, Y, X), np.float32))
    assert out.shape == (Z, Y, X)
    assert model.calls == [(C, Y, X)] * Z


@pytest.mark.parametrize("slice_shape", [(N, Y, X), (N, 1, Y, X)])
def test_predict_probas_per_z_stacks_to_nzyx(slice_shape):
    model = _FakeModel(proba_shape=slice_shape)
    out = predict_probas_per_z(model, np.zeros((C, Z, Y, X), np.float32))
    assert out.shape == (N, Z, Y, X)


@pytest.mark.parametrize("bad_shape", [(2, Y, X), (1, 1, Y, X), (X,)])
def test_segment_per_z_rejects_unexpected_shape(bad_shape):
    model = _FakeModel(seg_shape=bad_shape)
    with pytest.raises(ValueError, match="segment"):
        segment_per_z(model, np.zeros((C, Z, Y, X), np.float32))


@pytest.mark.parametrize("bad_shape", [(N, 2, Y, X), (Y, X), (N, 1, 1, Y, X)])
def test_predict_probas_per_z_rejects_unexpected_shape(bad_shape):
    model = _FakeModel(proba_shape=bad_shape)
    with pytest.raises(ValueError, match="predict_probas"):
        predict_probas_per_z(model, np.zeros((C, Z, Y, X), np.float32))


def test_single_z_frame_goes_to_model_whole():
    """Z == 1: the whole frame is passed once and the output returned as is."""
    model = _FakeModel(seg_shape=(1, Y, X), proba_shape=(N, 1, Y, X))
    frame = np.zeros((C, 1, Y, X), np.float32)
    assert segment_per_z(model, frame).shape == (1, Y, X)
    assert predict_probas_per_z(model, frame).shape == (N, 1, Y, X)
    assert model.calls == [(C, 1, Y, X)] * 2
