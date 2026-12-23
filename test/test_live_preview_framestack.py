"""Tests for the live preview's lazy frame stack (``_live_preview_reader._FrameStack``, F7).

The preview layers hand napari ``_FrameStack`` objects instead of dask arrays. Indexing must
follow numpy, compute only the frames it selects, and never more. Synthetic data only.
"""
import numpy as np
import pytest

FRAME = (3, 4, 5)


def _make(n=6, dtype=np.uint16):
    from behav3d.napari._live_preview_reader import _FrameStack

    calls = []
    truth = np.arange(n * int(np.prod(FRAME)), dtype=dtype).reshape((n,) + FRAME)

    def block(t):
        calls.append(t)
        return truth[t][np.newaxis]

    stack = _FrameStack([lambda t=t: block(t) for t in range(n)], FRAME, dtype)
    return stack, truth, calls


def test_metadata_without_computing():
    stack, truth, calls = _make()
    assert stack.shape == truth.shape and stack.dtype == truth.dtype and stack.ndim == 4
    assert stack.size == truth.size and len(stack) == 6 and stack.nbytes == truth.nbytes
    assert stack.chunks == (1,) + FRAME
    assert not hasattr(stack, "__dask_graph__")
    assert calls == []


_MASK = np.array([True, False, False, True, False, False])


@pytest.mark.parametrize("key, frames", [
    (2, [2]), (-1, [5]), (np.int64(3), [3]), ((1, 2), [1]), ((1, 2, slice(None), slice(1, 4)), [1]),
    ((0, Ellipsis, 2), [0]), ((Ellipsis,), [0, 1, 2, 3, 4, 5]), ((slice(1, 4), 0), [1, 2, 3]),
    ((slice(None, None, 2), 1, 2), [0, 2, 4]), ((slice(4, 1, -1),), [2, 3, 4]), (([0, 3], 1), [0, 3]),
    ((np.array([5, 1]),), [1, 5]), ((_MASK, slice(None), 0), [0, 3]), ((slice(3, 3),), []),
    ((slice(3, 3), 1), []), ((2, slice(None), slice(None), 4), [2]),
])
def test_indexing_matches_numpy_and_computes_only_the_frames_asked(key, frames):
    stack, truth, calls = _make()
    got = stack[key]
    want = truth[key]
    assert isinstance(got, np.ndarray)
    assert got.shape == want.shape and got.dtype == want.dtype and np.array_equal(got, want)
    assert sorted(calls) == frames, (key, calls)  # each selected frame computed once, no other


def test_bare_slice_is_lazy_and_shares_blocks():
    stack, truth, calls = _make()
    short = stack[1:4]
    assert type(short) is type(stack) and short.shape == (3,) + FRAME and calls == []
    assert np.array_equal(short[-1], truth[3]) and calls == [3]
    assert np.array_equal(stack[:0][...], truth[:0])


def test_whole_stack_array_and_errors():
    stack, truth, calls = _make()
    full = np.asarray(stack)
    assert np.array_equal(full, truth) and calls == list(range(6))
    assert np.asarray(stack, dtype=np.float32).dtype == np.float32
    for bad in (6, -7, (0, None), (Ellipsis, 0, Ellipsis), (0, 0, 0, 0, 0), ([0, 1], [0, 1])):
        with pytest.raises(IndexError):
            stack[bad]


def test_napari_accepts_it_as_layer_data():
    """napari's layer-data protocol, an Image and a Labels layer slice it lazily."""
    from napari.layers import Image, Labels
    from napari.layers._data_protocols import assert_protocol

    stack, truth, calls = _make()
    assert_protocol(stack)
    img = Image(stack, contrast_limits=(0, 400), multiscale=False)
    lab = Labels(stack, multiscale=False)
    for layer in (img, lab):
        layer._slice_dims(_dims_at(layer, t=4, z=1))
    assert np.array_equal(np.asarray(img._slice.image.raw), truth[4, 1])
    assert set(calls) <= {0, 4}, calls  # the first frame for the initial slice, then frame 4


def _dims_at(layer, t, z):
    from napari.components import Dims

    dims = Dims(ndim=4, ndisplay=2)
    dims.range = [(0, s - 1, 1) for s in layer.data.shape]
    dims.set_current_step(0, t)
    dims.set_current_step(1, z)
    return dims
