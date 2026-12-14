from pathlib import Path
import numpy as np

# pip install readlif
from readlif.reader import LifFile


def _get_liff_series_dims(img_series):
    """Extract dimension sizes from a readlif image series object."""
    n_channels = img_series.channels
    n_z = img_series.nz if hasattr(img_series, 'nz') else (
        img_series.dims.z if hasattr(img_series, 'dims') and hasattr(img_series.dims, 'z') else 1
    )
    n_t = img_series.nt if hasattr(img_series, 'nt') else 1
    height = img_series.dims.y if hasattr(img_series, 'dims') and hasattr(img_series.dims, 'y') else img_series.dims[1]
    width = img_series.dims.x if hasattr(img_series, 'dims') and hasattr(img_series.dims, 'x') else img_series.dims[0]
    return n_t, n_channels, n_z, height, width


def normalize_series(series):
    """Return the requested series as text, or None for "not specified"."""
    if series is None:
        return None
    text = str(series).strip()
    if not text or text.lower() in ("nan", "none", "<na>"):
        return None
    return text


def _get_series(lf, series=None):
    """
    Return one image of an open LifFile.

    ``series`` is the image name or its 0-based index; empty means the first.
    """
    if len(lf.image_list) == 0:
        raise ValueError("No images found in LIF file")
    wanted = normalize_series(series)
    if wanted is None:
        return lf.get_image(0)
    names = [str(entry.get("name", "")) for entry in lf.image_list]
    if wanted in names:
        return lf.get_image(names.index(wanted))
    if wanted.isdigit() and int(wanted) < len(names):
        return lf.get_image(int(wanted))
    raise ValueError(
        f"Image '{wanted}' was not found in the LIF file. "
        f"Available images: {', '.join(names)}"
    )


def _pixel_sizes(img_series):
    """
    Pixel sizes (µm) and time interval (s) of one image.

    readlif reports ``scale`` as pixels per µm (x, y, z) and frames per
    second (t), so each value is inverted here.
    """
    scale = tuple(getattr(img_series, "scale", None) or ())
    scale = scale + (None,) * (4 - len(scale))
    keys = ("elsize_x", "elsize_y", "elsize_z", "time_interval")
    return {
        key: (1.0 / float(value) if value else None)
        for key, value in zip(keys, scale)
    }


def list_liff_series(path):
    """Return one dict per image stored in a .lif/.liff file."""
    lf = LifFile(str(path))
    out = []
    for index, entry in enumerate(lf.image_list):
        img_series = lf.get_image(index)
        n_t, n_channels, n_z, height, width = _get_liff_series_dims(img_series)
        out.append({
            "index": index,
            "name": str(entry.get("name", index)),
            "size_t": int(n_t),
            "channels": int(n_channels),
            "size_z": int(n_z),
            "size_y": int(height),
            "size_x": int(width),
            **_pixel_sizes(img_series),
        })
    return out


def _get_liff_frame(img_series, z, t, c):
    """Get a single frame, handling different readlif API versions."""
    try:
        return np.asarray(img_series.get_frame(z=z, t=t, c=c))
    except TypeError:
        return np.asarray(img_series.get_frame(z=z, t=t, channel=c))


def load_liff_timepoint_czyx(path, t, series=None):
    """
    Load a single timepoint from a LIF file.
    Returns array in CZYX order (C, Z, Y, X) without loading other timepoints.
    """
    img_series = _get_series(LifFile(str(path)), series)
    _, n_channels, n_z, _, _ = _get_liff_series_dims(img_series)

    z_slices = []
    for z in range(n_z):
        c_slices = [_get_liff_frame(img_series, z=z, t=t, c=c) for c in range(n_channels)]
        z_slices.append(np.stack(c_slices, axis=0))  # (C, Y, X)
    return np.stack(z_slices, axis=1)  # (C, Z, Y, X)


def _load_liff_raw(path, series=None):
    """
    Internal helper: open a .lif file and return (array, dims_string).
    Returns array in (T, C, Z, Y, X) order.
    """
    img_series = _get_series(LifFile(str(path)), series)
    n_t, n_channels, n_z, _, _ = _get_liff_series_dims(img_series)

    frames = []
    for t in range(n_t):
        time_frames = []
        for z in range(n_z):
            channel_frames = [_get_liff_frame(img_series, z=z, t=t, c=c) for c in range(n_channels)]
            time_frames.append(np.stack(channel_frames, axis=0))  # (C, Y, X)
        frames.append(np.stack(time_frames, axis=0))  # (Z, C, Y, X)

    arr = np.stack(frames, axis=0)              # (T, Z, C, Y, X)
    arr = np.transpose(arr, axes=(0, 2, 1, 3, 4))  # → (T, C, Z, Y, X)
    dims = "TCZYX"
    return arr, dims


def load_liff_channel_display(path, series=None):
    """Channel colors and display ranges saved by the microscope software."""
    from ..channel_display import parse_lif_channels

    lf = LifFile(str(path))
    wanted = _get_series(lf, series).name
    elements = [e for e in lf.xml_root.iter("Element") if e.find("./Data/Image") is not None]
    names = [str(entry.get("name", "")) for entry in lf.image_list]
    # Both lists are in file order; if they disagree, report nothing.
    if len(elements) != len(names) or wanted not in names:
        return []
    return parse_lif_channels(elements[names.index(wanted)])


def load_liff(path, series=None):
    """
    Load a .lif/.liff file and return data as (T, C, Z, Y, X).
    
    The readlif library always addresses frames by (t, z, c), so the
    returned array is always 5D TCZYX — including singletons at size 1
    (e.g. T=1, C=1, or Z=1).
    """
    arr, _dims = _load_liff_raw(path, series=series)
    return arr


def get_liff_dimension_order(path=None):
    """
    Return the axis order for LIF files.

    LIF always has all 5 dimensions (T, C, Z, Y, X) — the readlif API addresses
    frames by (t, z, c), so the order is always TCZYX even when T=1, C=1, or Z=1.
    """
    return "TCZYX"


def get_liff_shape(path, take_dims="TCZYX", series=None):
    """
    Return the shape of a .lif/.liff file for the requested axes (default: TCZYX).
    
    Gets shape without loading the full image data into memory.
    """
    lf = LifFile(str(path))
    if len(lf.image_list) == 0:
        return [1] * len(take_dims)

    n_t, n_channels, n_z, height, width = _get_liff_series_dims(_get_series(lf, series))

    size_by_dim = {
        'T': n_t,
        'C': n_channels,
        'Z': n_z,
        'Y': height,
        'X': width
    }
    
    out_shape = [int(size_by_dim.get(ax, 1)) for ax in take_dims]
    return out_shape


def load_liff_metadata(path, series=None):
    """
    Load metadata from a .lif/.liff file (pixel sizes, time interval, etc).

    Returns a dict with keys: elsize_x, elsize_y, elsize_z, time_interval
    (in micrometers and seconds, respectively); missing values are None.
    """
    lf = LifFile(str(path))
    if len(lf.image_list) == 0:
        return _pixel_sizes(None)
    return _pixel_sizes(_get_series(lf, series))


def load_elsizes_liff(path, series=None):
    """
    Load element sizes (pixel distances) from a .lif/.liff file.

    Returns a dict with keys: x, y, z (in micrometers), t (time interval),
    elsize_unit, time_interval_unit.

    Note: If metadata cannot be extracted from the file, values will be None
    and should be specified manually in the metadata CSV.
    """
    metadata = load_liff_metadata(path, series=series)

    return {
        "x": metadata.get('elsize_x'),
        "y": metadata.get('elsize_y'),
        "z": metadata.get('elsize_z'),
        "elsize_unit": "µm",
        "t": metadata.get('time_interval'),
        "time_interval_unit": "s"
    }
