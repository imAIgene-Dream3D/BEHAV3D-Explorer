"""Tests for the ConvPaint feature-extractor names and channel choice.

Run with:  python -m unittest discover -s test -p "test_convpaint_options.py"
"""
import importlib.util
import unittest

from behav3d.preprocessing.segmentation import convpaint_label_map as lm
from behav3d.preprocessing.segmentation import convpaint_train as ct


class FeatureExtractorNameTest(unittest.TestCase):
    def test_every_menu_entry_is_a_name_convpaint_knows(self):
        from napari_convpaint.convpaint_model import ConvpaintModel

        ConvpaintModel._init_fe_models_dict()
        known = set(ConvpaintModel.STD_MODELS)

        if importlib.util.find_spec("ilastik") is None:
            known.add("ilastik")  # optional; the menu marks it "not installed"
        missing = [alias for _, alias in ct.CONVPAINT_FE_OPTIONS if alias not in known]

        self.assertEqual(missing, [])

    def test_old_saved_names_are_translated(self):
        self.assertEqual(lm.normalize_fe_alias("dino"), "dinov2")
        self.assertEqual(lm.normalize_fe_alias("dino-jafar"), "dinov2-jafar")
        self.assertEqual(lm.normalize_fe_alias("vgg"), "vgg")


class ChannelChoiceTest(unittest.TestCase):
    def test_saved_choice_wins(self):
        self.assertEqual(lm.resolve_input_channels([2], [0, 1], 4), [2])

    def test_choice_that_no_longer_fits_the_image_falls_back(self):
        self.assertEqual(lm.resolve_input_channels([7], [0, 1], 4), [0, 1])
        self.assertEqual(lm.resolve_input_channels(None, [], 3), [0, 1, 2])

    def test_one_or_several_channels_are_processed_one_by_one(self):
        # "single" makes ConvPaint read a (C, Z, Y, X) array as a time series.
        self.assertEqual(lm.channel_mode_for(1, as_rgb=False), "multi")
        self.assertEqual(lm.channel_mode_for(2, as_rgb=False), "multi")

    def test_rgb_only_with_exactly_three_channels(self):
        self.assertEqual(lm.channel_mode_for(3, as_rgb=True), "rgb")
        self.assertEqual(lm.channel_mode_for(2, as_rgb=True), "multi")


if __name__ == "__main__":
    unittest.main()
