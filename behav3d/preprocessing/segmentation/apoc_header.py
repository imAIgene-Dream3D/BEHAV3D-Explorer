"""Settings and training signature stored in the header of an APOC ``.cl`` file.

An APOC classifier file starts with a ``key = value`` comment block closed by
``*/``. APOC writes its own keys first (and reads only the first 25 lines);
BEHAV3D-Explorer adds the input channels, and with this module:

* ``segment_types = tcell`` — the segment type(s) the file classifies (label 2, 3, …);
* ``postprocessing = {"tcell": {"strategy": …, "prob_mask_threshold": …}}`` —
  strategy and the post-processing settings that strategy uses (one-line JSON);
* ``created_by = BEHAV3D-Explorer`` — who wrote these lines;
* ``training_signature = <hex>`` — what the classifier was trained on, so an
  unchanged retrain can be detected.

Other tools read these keys from BEHAV3D-Explorer classifiers: keep the format
stable. Qt-free: used by training and by the batch segmentation queue.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

KEY_SEGMENT_TYPES = "segment_types"
KEY_POSTPROCESSING = "postprocessing"
KEY_CREATED_BY = "created_by"
KEY_TRAINING_SIGNATURE = "training_signature"
CREATED_BY = "BEHAV3D-Explorer"
_HEADER_LINES = 80

# Header lines that describe how a classifier is *used*, not what it computes.
# They are left out of the classifier fingerprint, so editing a threshold never
# makes finished segmentations look stale (the settings enter the fingerprint
# separately, through the effective config).
SETTINGS_KEYS = (KEY_SEGMENT_TYPES, KEY_POSTPROCESSING, KEY_CREATED_BY, KEY_TRAINING_SIGNATURE)

POST_KEYS = (
    "prob_mask_threshold",
    "prob_seed_threshold",
    "edt_threshold",
    "segment_size_min",
    "opening_nr_pixels",
    "fill_holes",
    "peak_min_distance",
    "peak_min_ratio",
)

_EDT = ["fill_holes", "opening_nr_pixels", "edt_threshold", "segment_size_min"]
STRATEGY_POST_KEYS = {
    "APOC Probability Map + Watershed": ["prob_mask_threshold", "prob_seed_threshold",
                                         "opening_nr_pixels", "segment_size_min"],
    "APOC Mask + EDT/Watershed Resegmentation": _EDT,
    "APOC Mask + Peak EDT/Watershed Resegmentation": _EDT + ["peak_min_distance", "peak_min_ratio"],
    "APOC (Direct Instance Segmentation)": [],
}


# ---------------------------------------------------------------------------
# Header read / write
# ---------------------------------------------------------------------------

def read_header(path) -> Dict[str, str]:
    """``{key: value}`` of the header comment of a ``.cl`` file (empty when missing)."""
    out: Dict[str, str] = {}
    if not path:
        return out
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as f:
            for _ in range(_HEADER_LINES):
                line = f.readline()
                if not line or line.strip() == "*/":
                    break
                key, sep, value = line.strip().partition(" = ")
                if sep and key and key not in out:
                    out[key] = value.strip()
    except OSError:
        pass
    return out


def write_header(path, values: Mapping[str, object]) -> None:
    """Insert or replace header lines, atomically.

    APOC re-reads the ``.cl`` file on every prediction, so a segmentation run
    using this classifier must never see half a file: the new content is written
    next to it and moved over it with ``os.replace``.
    """
    path = Path(path)
    if not values or not path.exists():
        return
    content = path.read_text(encoding="utf-8")
    newline = "\r\n" if "\r\n" in content else "\n"
    lines = content.splitlines(keepends=True)
    end = next((i for i, line in enumerate(lines[:_HEADER_LINES]) if line.strip() == "*/"), None)
    if end is None:
        lines = ["/*" + newline, "*/" + newline] + lines
        end = 1
    todo = {str(k): str(v) for k, v in values.items()}
    for i in range(end):
        key = lines[i].strip().partition(" = ")[0]
        if key in todo:
            lines[i] = f"{key} = {todo.pop(key)}{newline}"
    lines[end:end] = [f"{k} = {v}{newline}" for k, v in todo.items()]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Settings (strategy + post-processing)
# ---------------------------------------------------------------------------

def postprocessing_for(strategy: str, cfg: Mapping[str, object]) -> Dict[str, object]:
    """The strategy and the post-processing values it uses, from a tab config (``None`` values left out)."""
    out: Dict[str, object] = {"strategy": str(strategy)}
    for key in STRATEGY_POST_KEYS.get(str(strategy), []):
        value = cfg.get(key)
        if value is not None:
            out[key] = value
    return out


def settings_values(cell_type: str, strategy: str, cfg: Mapping[str, object]) -> Dict[str, str]:
    """Header values that store one cell type's strategy and post-processing."""
    post = {str(cell_type): postprocessing_for(strategy, cfg)}
    return {
        KEY_SEGMENT_TYPES: str(cell_type).replace("|", "/"),
        KEY_POSTPROCESSING: json.dumps(post, sort_keys=True, separators=(",", ":")),
        KEY_CREATED_BY: CREATED_BY,
    }


def shared_settings_values(types: Sequence[Tuple[str, str, Mapping[str, object]]]) -> Dict[str, str]:
    """Header values of a shared classifier: ``types`` = ``[(cell type, strategy, cfg), …]`` in label
    order (the first is label 2, the next 3, …)."""
    post = {str(ct): postprocessing_for(strategy, cfg) for ct, strategy, cfg in types}
    return {
        KEY_SEGMENT_TYPES: "|".join(str(ct).replace("|", "/") for ct, _s, _c in types),
        KEY_POSTPROCESSING: json.dumps(post, sort_keys=True, separators=(",", ":")),
        KEY_CREATED_BY: CREATED_BY,
    }


def segment_types(path_or_header) -> List[str]:
    """The segment types a classifier file classifies, in label order (label 2, 3, …); empty when unknown."""
    header = path_or_header if isinstance(path_or_header, Mapping) else read_header(path_or_header)
    return [t.strip() for t in str(header.get(KEY_SEGMENT_TYPES, "")).split("|") if t.strip()]


def _postprocessing_dict(header: Mapping[str, str]) -> Dict[str, object]:
    try:
        value = json.loads(header.get(KEY_POSTPROCESSING) or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def read_postprocessing(path_or_header, cell_type: str) -> Optional[Dict[str, object]]:
    """The saved strategy/post-processing of ``cell_type``, or None.

    A file naming one segment type also answers for another name (the cell type
    may be called differently in the project it is used in).
    """
    header = path_or_header if isinstance(path_or_header, Mapping) else read_header(path_or_header)
    raw = header.get(KEY_POSTPROCESSING)
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(value, dict) or not value:
        return None
    entry = value.get(str(cell_type))
    if entry is None and len(value) == 1:
        entry = next(iter(value.values()))
    return dict(entry) if isinstance(entry, dict) else None


def write_settings_if_changed(path, cell_type: str, strategy: str, cfg: Mapping[str, object]) -> bool:
    """Write strategy + post-processing into the header unless it already holds them. True when written."""
    path = Path(path)
    if not path.exists():
        return False
    header = read_header(path)
    types = segment_types(header)
    if len(types) > 1:
        # A shared classifier: replace only this cell type's entry, keep the others.
        if str(cell_type) not in types:
            return False
        post = _postprocessing_dict(header)
        post[str(cell_type)] = postprocessing_for(strategy, cfg)
        values = {
            KEY_POSTPROCESSING: json.dumps(post, sort_keys=True, separators=(",", ":")),
            KEY_CREATED_BY: CREATED_BY,
        }
    else:
        values = settings_values(cell_type, strategy, cfg)
    if all(header.get(k) == v for k, v in values.items()):
        return False
    write_header(path, values)
    return True


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

def classifier_fingerprint(path) -> Optional[str]:
    """Identify what a classifier file *computes*, for the segmentation journals.

    Like ``segment_journal.file_fingerprint`` but blind to the settings lines
    (:data:`SETTINGS_KEYS`), so saving a new threshold or a training signature
    into the file does not invalidate finished outputs. A file without any of
    those lines gets exactly ``file_fingerprint``'s value, so outputs made
    before this existed stay valid.
    """
    from behav3d.preprocessing.segmentation.segment_journal import file_fingerprint

    p = Path(path) if path else None
    if p is None or not p.exists():
        return None
    header = read_header(p)
    if not any(k in header for k in SETTINGS_KEYS):
        return file_fingerprint(p)
    prefixes = tuple(f"{k} = ".encode() for k in SETTINGS_KEYS)
    h = hashlib.sha256()
    try:
        with p.open("rb") as f:
            in_header = True
            for n, line in enumerate(f):
                if in_header:
                    stripped = line.strip()
                    if stripped == b"*/" or n >= _HEADER_LINES:
                        in_header = False
                    elif stripped.startswith(prefixes):
                        continue
                h.update(line)
    except OSError:
        return file_fingerprint(p)
    return "s" + h.hexdigest()[:15]


# ---------------------------------------------------------------------------
# Effective config (queue/YAML wins, header fills the gaps)
# ---------------------------------------------------------------------------

def _present(cfg: Mapping[str, object], ct: str, key: str) -> bool:
    return cfg.get(f"apoc_{ct}_{key}") is not None or cfg.get(f"{ct}_{key}") is not None


def effective_config(cfg: Optional[Mapping[str, object]], cell_type: str, opencl_path,
                     strategy: str) -> Dict[str, object]:
    """``cfg`` with the classifier file's saved post-processing filled in where ``cfg`` has no value.

    Only keys the effective ``strategy`` uses are filled, so a tab that reports
    ``None`` for widgets its strategy never created keeps its old fingerprint.
    The queue/YAML settings always win.
    """
    out = dict(cfg or {})
    saved = read_postprocessing(opencl_path, cell_type) if opencl_path else None
    if not saved:
        return out
    for key in STRATEGY_POST_KEYS.get(str(strategy), []):
        if key in saved and not _present(out, cell_type, key):
            out[f"apoc_{cell_type}_{key}"] = saved[key]
    return out


def fill_missing(saved_cfg: Mapping[str, object], header_post: Optional[Mapping[str, object]],
                 keys: Iterable[str] = POST_KEYS) -> Dict[str, object]:
    """Tab config with header post-processing filled in for keys the saved (YAML) config lacks."""
    out = dict(saved_cfg)
    for key in keys:
        if out.get(key) is None and header_post and header_post.get(key) is not None:
            out[key] = header_post[key]
    return out
