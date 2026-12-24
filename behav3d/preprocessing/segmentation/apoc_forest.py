"""One forest pass per classifier: the class map and class probabilities together.

APOC turns a trained random forest into a small OpenCL program (the ``.cl``
file). For every voxel it adds up the trees' votes per class (``s0``, ``s1``,
…) and then writes **one** image: the winning class (``ObjectSegmenter`` /
``PixelClassifier``) or, in a patched copy, one class's share of the votes
(``_get_probability_classifier``). Getting the class map and a probability map,
or the probabilities of several classes, therefore meant running the whole
forest again for each image.

:func:`forest_runner` patches the program to write the class map *and* the
probabilities of the requested classes in the same pass. The vote sums and the
arithmetic are APOC's own, so the outputs equal the separate passes:

* class map: APOC's argmax loop, unchanged;
* probability of class ``k``: ``s{k-1} / (s0 + s1 + …)``, summed in APOC's order;
* segments of class ``k`` (:func:`segments_of`): ``ObjectSegmenter.predict``'s
  own ``equal_constant`` + ``connected_components_labeling_diamond``.
"""
from __future__ import annotations

import os
import re
import tempfile
from typing import Dict, List, Sequence, Tuple

_CLASS_VAR = re.compile(r" float (s\d+)=0;")
_HEADER_OUT = "IMAGE_out_TYPE out)"
_LABEL_WRITE = re.compile(r" WRITE_IMAGE \(out, POS_out_INSTANCE\(x,y,z,0\), cls\);\n\}\s*$")

_cache: Dict[Tuple, "ForestRunner"] = {}


def n_classes_of(path) -> int:
    """Number of classes (background included) the classifier program votes for."""
    with open(path, "r") as f:
        return len(_CLASS_VAR.findall(f.read()))


def _patched_program(content: str, prob_classes: Sequence[int]) -> str:
    """The label program, also writing ``s{k-1} / sum_s`` to an extra float image ``p{k}`` per class ``k``."""
    class_vars = _CLASS_VAR.findall(content)
    n = len(class_vars)
    for k in prob_classes:
        if not 1 <= k <= n:
            raise ValueError(f"Class {k} is not in this classifier (classes 1..{n}).")
    if content.count(_HEADER_OUT) != 1 or not _LABEL_WRITE.search(content):
        raise ValueError("Unexpected APOC classifier program: cannot add probability outputs.")
    header = _HEADER_OUT[:-1] + "".join(f", IMAGE_p{k}_TYPE p{k}" for k in prob_classes) + ")"
    footer = " WRITE_IMAGE (out, POS_out_INSTANCE(x,y,z,0), cls);\n"
    footer += f" float sum_s={' + '.join(class_vars)};\n"
    for k in prob_classes:
        footer += f" WRITE_IMAGE (p{k}, POS_p{k}_INSTANCE(x,y,z,0), s{k - 1} / sum_s);\n"
    footer += "}\n"
    content = content.replace(_HEADER_OUT, header)
    return _LABEL_WRITE.sub(lambda _m: footer, content)


class ForestRunner:
    """Runs a classifier program once per image, returning its class map and class probabilities."""

    def __init__(self, program_path: str, prob_classes: Sequence[int], temp: bool):
        self.program_path = program_path
        self.prob_classes = list(prob_classes)
        self.temp = temp
        self.passes = 0  # forest passes run (for tests and benchmarks)

    def run(self, features) -> Tuple[object, Dict[int, object]]:
        """``(class map, {class: probability})`` from one pass over ``features`` (APOC's feature list).

        The class map is a GPU label image like ``PixelClassifier.predict``'s; the
        probabilities are float32 GPU images like the probability classifier's.
        """
        import pyclesperanto_prototype as cle

        features = list(features)
        class_map = cle.create_labels_like(features[0])
        probs = {k: cle.create(features[0].shape) for k in self.prob_classes}
        parameters = {f"in{i}": f for i, f in enumerate(features)}
        parameters["out"] = class_map
        for k, image in probs.items():
            parameters[f"p{k}"] = image
        cle.execute(None, self.program_path, "predict", features[0].shape, parameters)
        self.passes += 1
        return class_map, probs

    def discard(self) -> None:
        if self.temp:
            try:
                os.remove(self.program_path)
            except OSError:
                pass


def forest_runner(clf, prob_classes: Sequence[int] = ()) -> ForestRunner:
    """A :class:`ForestRunner` for a loaded APOC classifier that also writes the probabilities of
    ``prob_classes`` (APOC class numbers: 1 = background, 2, 3, … = the other classes).

    The patched program is a temp copy, cached per classifier file version and
    class list; a newer file version replaces (and deletes) the older copy.
    """
    src = str(clf.opencl_file)
    prob_classes = sorted({int(k) for k in prob_classes})
    st = os.stat(src)
    key = (src, int(st.st_mtime_ns), int(st.st_size), tuple(prob_classes))
    runner = _cache.get(key)
    if runner is not None:
        return runner
    for old in [k for k in _cache if k[0] == src and k[3] == key[3]]:
        _cache.pop(old).discard()
    if not prob_classes:
        runner = ForestRunner(src, [], temp=False)
    else:
        with open(src, "r") as f:
            program = _patched_program(f.read(), prob_classes)
        fd, path = tempfile.mkstemp(suffix=".cl", prefix="apoc_forest_")
        with os.fdopen(fd, "w") as f:
            f.write(program)
        runner = ForestRunner(path, prob_classes, temp=True)
    _cache[key] = runner
    return runner


def segments_of(class_map, k: int):
    """Connected objects of class ``k``: exactly ``ObjectSegmenter.predict`` with positive class ``k``."""
    import pyclesperanto_prototype as cle

    binary = cle.equal_constant(class_map, constant=int(k))
    return cle.connected_components_labeling_diamond(binary)


def clear_cache() -> None:
    """Delete every patched program (tests, or when classifiers are replaced)."""
    for runner in _cache.values():
        runner.discard()
    _cache.clear()


__all__: List[str] = ["ForestRunner", "forest_runner", "segments_of", "n_classes_of", "clear_cache"]
