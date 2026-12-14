"""Tests for adding, removing and checking the Metadata Builder's sample forms.

Run with:  python -m unittest discover -s test -p "test_sample_forms.py"
"""
import copy
import unittest

from behav3d.napari import _sample_forms as forms

SERIES = [
    {"name": "icr/Series017", "value": "icr/Series017", "elsize_x": 0.505, "elsize_z": 2.014},
    {"name": "relapse/Series004", "value": "relapse/Series004", "elsize_x": 0.25, "elsize_z": 1.0},
    {"name": "relapse/Series005", "value": "relapse/Series005", "elsize_x": 0.25, "elsize_z": 1.0},
]
FIRST, SECOND, THIRD = (s["value"] for s in SERIES)


def _state(name="", path="", series="", well="", line=""):
    return {
        "basic": {
            "sample_name": name,
            "well": well,
            "raw_image_path": path,
            "image_series": series,
            "pixel_distance_xy": 0.5,
            "pixel_distance_z": 2.0,
        },
        "dead_channel": {"number": 3, "mask_path": ""},
        "cell_types": {"tcell": {"line": line, "segments_image_path": ""}},
    }


def _names(states):
    return [s["basic"]["sample_name"] for s in states]


class EmptyFormTest(unittest.TestCase):
    def test_untouched_form_is_empty(self):
        self.assertTrue(forms.is_empty_state(_state()))

    def test_any_typed_text_makes_it_filled(self):
        for state in (_state(name="a"), _state(path="a.czi"), _state(well="A1"), _state(line="d1")):
            self.assertFalse(forms.is_empty_state(state))


class UsedImagesTest(unittest.TestCase):
    def test_other_forms_hold_their_images(self):
        states = [_state(path="f.lif", series=FIRST), _state("b", "f.lif", SECOND)]

        used = forms.used_images(states, 0, "f.lif")

        self.assertEqual(list(used), [SECOND])
        self.assertIn("b", used[SECOND])

    def test_a_named_source_form_holds_its_image_too(self):
        states = [_state("a", "f.lif", FIRST)]

        self.assertEqual(list(forms.used_images(states, 0, "f.lif")), [FIRST])

    def test_other_files_do_not_count(self):
        states = [_state(path="f.lif", series=FIRST), _state("b", "g.lif", SECOND)]

        self.assertEqual(forms.used_images(states, 0, "f.lif"), {})


class PlaceSeriesTest(unittest.TestCase):
    def test_source_form_then_new_forms(self):
        out = forms.place_series([_state(path="f.lif", series=FIRST, well="A1")], 0, SERIES)

        self.assertEqual(
            _names(out), ["icr_Series017", "relapse_Series004", "relapse_Series005"]
        )
        self.assertEqual(out[1]["basic"]["well"], "A1")
        self.assertEqual(out[1]["basic"]["pixel_distance_xy"], 0.25)

    def test_empty_forms_are_used_before_adding(self):
        states = [_state(path="f.lif", series=FIRST), _state(), _state("keep", "a.czi")]

        out = forms.place_series(states, 0, SERIES)

        self.assertEqual(
            _names(out), ["icr_Series017", "relapse_Series004", "keep", "relapse_Series005"]
        )

    def test_images_already_used_are_not_added_again(self):
        first = forms.place_series([_state(path="f.lif", series=FIRST)], 0, SERIES)

        second = forms.place_series(first, 0, SERIES)

        self.assertEqual(_names(second), _names(first))

    def test_a_removed_image_can_be_added_back(self):
        states = forms.place_series([_state(path="f.lif", series=FIRST)], 0, SERIES)
        del states[1]

        out = forms.place_series(states, 0, SERIES)

        self.assertEqual(
            _names(out), ["icr_Series017", "relapse_Series005", "relapse_Series004"]
        )

    def test_unticked_image_does_not_stay_in_an_unnamed_source(self):
        out = forms.place_series([_state(path="f.lif", series=FIRST)], 0, SERIES[1:])

        self.assertEqual([s["basic"]["image_series"] for s in out], [SECOND, THIRD])

    def test_typed_fields_are_copied_but_result_paths_are_not(self):
        source = _state(path="f.lif", series=FIRST, line="donor1")
        source["cell_types"]["tcell"]["segments_image_path"] = "old.zarr"
        source["dead_channel"]["mask_path"] = "mask.zarr"

        out = forms.place_series([source], 0, SERIES[:2])

        self.assertEqual(out[1]["cell_types"]["tcell"]["line"], "donor1")
        self.assertEqual(out[1]["cell_types"]["tcell"]["segments_image_path"], "")
        self.assertEqual(out[1]["dead_channel"], {"number": 3, "mask_path": ""})

    def test_names_stay_unique(self):
        states = [_state("relapse_Series004", "a.czi"), _state(path="f.lif", series=SECOND)]

        out = forms.place_series(states, 1, SERIES[1:2])

        self.assertEqual(out[1]["basic"]["sample_name"], "relapse_Series004_2")

    def test_input_states_are_not_changed(self):
        states = [_state(path="f.lif", series=FIRST)]
        before = copy.deepcopy(states)

        forms.place_series(states, 0, SERIES)

        self.assertEqual(states, before)


class ShrinkTest(unittest.TestCase):
    def test_empty_forms_go_first_from_the_end(self):
        states = [_state("a"), _state(), _state("b"), _state()]

        self.assertEqual(forms.shrink_plan(states, 2), ([1, 3], 0))

    def test_user_must_choose_when_filled_forms_have_to_go(self):
        states = [_state("a"), _state("b"), _state(), _state("c")]

        self.assertEqual(forms.shrink_plan(states, 1), ([2], 2))


class CarryOverTest(unittest.TestCase):
    def test_values_follow_the_population_name(self):
        blank = _state()
        blank["cell_types"] = {
            "nk": {"line": "", "segments_image_path": ""},
            "tcell": {"line": "", "segments_image_path": ""},
        }

        out = forms.carry_over(_state("a", line="d1"), blank)

        self.assertEqual(out["basic"]["sample_name"], "a")
        self.assertEqual(out["cell_types"]["tcell"]["line"], "d1")
        self.assertEqual(out["cell_types"]["nk"]["line"], "")

    def test_a_renamed_population_keeps_its_values(self):
        blank = _state()
        blank["cell_types"] = {"cart": {"line": "", "segments_image_path": ""}}

        out = forms.carry_over(_state(line="d1"), blank)

        self.assertEqual(out["cell_types"]["cart"]["line"], "d1")


class DuplicateTest(unittest.TestCase):
    def test_repeated_name_and_repeated_image_are_reported(self):
        messages = forms.find_duplicates(
            [("a", "f.lif", FIRST), ("a", "g.czi", ""), ("c", "f.lif", FIRST)]
        )

        self.assertEqual(len(messages), 2)

    def test_different_images_of_one_file_are_fine(self):
        self.assertEqual(
            forms.find_duplicates([("a", "f.lif", FIRST), ("b", "f.lif", SECOND)]), []
        )


if __name__ == "__main__":
    unittest.main()
