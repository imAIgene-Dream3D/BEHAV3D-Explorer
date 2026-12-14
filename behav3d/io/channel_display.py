"""Channel colors and display ranges stored with a raw image.

A display entry is ``{"colormap": str | None, "contrast_limits": [lo, hi] | None}``,
one per channel. ``None`` means "no preference".
"""
from pathlib import Path

import zarr

ZARR_ATTR = "behav3d_channel_display"

# Leica LUT names that napari knows under the same meaning.
_LUT_COLORS = {
    "red": "red", "green": "green", "blue": "blue", "cyan": "cyan",
    "magenta": "magenta", "yellow": "yellow", "gray": "gray", "grey": "gray",
}


def _is_zarr(path: Path) -> bool:
    return path.suffix == ".zarr" or str(path).endswith(".zarr.zip")


def parse_lif_channels(element) -> list:
    """Display entries of one ``<Element>`` image of a .lif XML header."""
    image = element.find("./Data/Image")
    if image is None:
        return []
    channels = image.findall("./ImageDescription/Channels/ChannelDescription")
    scaling = []
    for attachment in image.findall("./Attachment"):
        if attachment.get("Name") == "ViewerScaling":
            scaling = attachment.findall("./ChannelScalingInfo")
    if len(scaling) != len(channels):
        scaling = [None] * len(channels)

    out = []
    for channel, scale in zip(channels, scaling):
        limits = None
        if scale is not None:
            # Stored as fractions of the channel's full intensity range.
            full = 2 ** int(channel.get("Resolution", 8)) - 1
            low = round(float(scale.get("BlackValue", 0)) * full, 2)
            high = round(float(scale.get("WhiteValue", 1)) * full, 2)
            limits = [low, high] if high > low else None
        out.append({
            "colormap": _LUT_COLORS.get(str(channel.get("LUTName", "")).lower()),
            "contrast_limits": limits,
        })
    return out


def read_channel_display(path, series=None) -> list:
    """Display entries of a raw image; empty when it carries none or is unreadable."""
    path = Path(path)
    try:
        if _is_zarr(path):
            return list(zarr.open(str(path), mode="r").attrs.get(ZARR_ATTR, []))
        if path.suffix.lower() in (".lif", ".liff"):
            from .formats.liff import load_liff_channel_display

            return load_liff_channel_display(path, series=series)
    except Exception as exc:  # cosmetic information: never block loading
        print(f"  Channel colors not read from {path.name}: {exc}")
    return []


def store_channel_display(zarr_path, display: list) -> None:
    """Keep ``display`` inside a converted image so it survives the raw file."""
    if display:
        zarr.open(str(zarr_path), mode="r+").attrs[ZARR_ATTR] = display


def shared_channel_display(per_sample: list) -> list:
    """What all samples agree on.

    Colors are all-or-nothing, so a partial match cannot give two channels the
    same color. Contrast limits are compared channel by channel.
    """
    if not per_sample or not all(per_sample):
        return []
    if len({len(display) for display in per_sample}) != 1:
        return []
    first = per_sample[0]
    colors = [c.get("colormap") for c in first]
    same_colors = all([c.get("colormap") for c in d] == colors for d in per_sample)

    out = []
    for index, channel in enumerate(first):
        limits = channel.get("contrast_limits")
        same_limits = all(d[index].get("contrast_limits") == limits for d in per_sample)
        out.append({
            "colormap": channel.get("colormap") if same_colors else None,
            "contrast_limits": limits if same_limits else None,
        })
    return out
