"""
Qt-free rules for the Metadata Builder's sample forms.

A "state" is what ``_series_selector.read_form_state`` returns:
``{"basic": {...}, "dead_channel": {...}, "cell_types": {name: {...}}}``.
"""
import copy
import os

from behav3d.napari._series_selector import sample_name_from_series

_RESULT_PATH_FIELDS = ("segments_image_path", "tracks_image_path", "tracks_csv_path")
_TYPED_FIELDS = ("sample_name", "well", "raw_image_path", "dimension_order")


def _text(value) -> str:
    return str(value or "").strip().strip('"').strip("'")


def _path_key(path) -> str:
    text = _text(path)
    return os.path.normcase(os.path.normpath(text)) if text else ""


def is_empty_state(state: dict) -> bool:
    """True when nothing has been typed or picked in the form."""
    typed = [state["basic"].get(key) for key in _TYPED_FIELDS]
    typed.append(state["dead_channel"].get("mask_path"))
    for fields in state["cell_types"].values():
        typed.extend(fields.values())
    return not any(_text(value) for value in typed)


def used_images(states: list, source: int, path: str) -> dict:
    """
    Images of ``path`` that are already samples: ``{image: "Sample n (name)"}``.

    The source form only counts once it has a name, so before that its
    pre-selected image can still be unticked.
    """
    wanted = _path_key(path)
    used = {}
    for index, state in enumerate(states):
        basic = state["basic"]
        name = _text(basic.get("sample_name"))
        if index == source and not name:
            continue
        image = basic.get("image_series")
        if image and _path_key(basic.get("raw_image_path")) == wanted:
            used[image] = f"Sample {index + 1}" + (f" ({name})" if name else "")
    return used


def _unique_name(name: str, taken: set) -> str:
    candidate, n = name, 2
    while candidate in taken:
        candidate, n = f"{name}_{n}", n + 1
    return candidate


def _image_state(template: dict, info: dict, taken: set) -> dict:
    """A copy of ``template`` pointing at one image of its file."""
    state = copy.deepcopy(template)
    basic = state["basic"]
    basic["sample_name"] = _unique_name(sample_name_from_series(info["name"]), taken)
    basic["image_series"] = info["value"]
    if info.get("elsize_x"):
        basic["pixel_distance_xy"] = info["elsize_x"]
    if info.get("elsize_z"):
        basic["pixel_distance_z"] = info["elsize_z"]
    # Results belong to one image, so they are never copied to the others.
    for fields in state["cell_types"].values():
        for key in _RESULT_PATH_FIELDS:
            if key in fields:
                fields[key] = ""
    if "mask_path" in state["dead_channel"]:
        state["dead_channel"]["mask_path"] = ""
    return state


def place_series(states: list, source: int, chosen: list) -> list:
    """
    Return new states with one form per chosen image that is not yet a sample.

    Images go into the source form (if it has no name yet), then into empty
    forms, then into new forms. Filled forms are never overwritten.
    """
    template = states[source]
    used = used_images(states, source, template["basic"]["raw_image_path"])
    pending = [info for info in chosen if info["value"] not in used]
    if not pending:
        return list(states)

    slots = [] if _text(template["basic"].get("sample_name")) else [source]
    slots += [i for i, s in enumerate(states) if i != source and is_empty_state(s)]

    out = list(states)
    taken = {_text(s["basic"].get("sample_name")) for s in states}
    for position, info in enumerate(pending):
        state = _image_state(template, info, taken)
        taken.add(state["basic"]["sample_name"])
        if position < len(slots):
            out[slots[position]] = state
        else:
            out.append(state)
    return out


def shrink_plan(states: list, target: int) -> tuple:
    """
    How to get down to ``target`` forms: ``(empty forms to drop, number of
    filled forms the user still has to choose)``.
    """
    excess = max(0, len(states) - target)
    empty = [i for i, s in enumerate(states) if is_empty_state(s)]
    auto = empty[len(empty) - min(excess, len(empty)):]
    return auto, excess - len(auto)


def carry_over(old: dict, blank: dict) -> dict:
    """``blank`` (a freshly built form) filled with the values of ``old``."""
    state = copy.deepcopy(blank)
    for section in ("basic", "dead_channel"):
        for key in state[section]:
            if key in old[section]:
                state[section][key] = old[section][key]

    before, after = old["cell_types"], state["cell_types"]
    pairs = [(name, name) for name in after if name in before]
    gone = [name for name in before if name not in after]
    added = [name for name in after if name not in before]
    if len(gone) == len(added):  # renamed populations keep their order
        pairs += list(zip(gone, added))
    for old_name, new_name in pairs:
        for key in after[new_name]:
            after[new_name][key] = before[old_name].get(key, after[new_name][key])
    return state


def find_duplicates(rows: list) -> list:
    """Messages for repeated names or images in ``[(name, path, image), ...]``."""
    messages = []
    names, images = {}, {}
    for number, (name, path, image) in enumerate(rows, start=1):
        label = f"Sample {number}"
        name = _text(name)
        if name:
            if name in names:
                messages.append(f"{names[name]} and {label} have the same name '{name}'.")
            names.setdefault(name, label)
        key = (_path_key(path), image or "")
        if key[0]:
            if key in images:
                what = f"the image '{image}' of " if image else ""
                messages.append(
                    f"{images[key]} and {label} use {what}the same file: {_text(path)}"
                )
            images.setdefault(key, label)
    return messages
