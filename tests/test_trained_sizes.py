"""`kura run plan` shows the image sizes AI-Toolkit will train, which `resolution` alone does not say."""

from __future__ import annotations

import unittest

from kura.backends.ai_toolkit import (
    AI_TOOLKIT_PINNED_MODEL_ARCHS, AI_TOOLKIT_SIZE_MULTIPLES, trained_sizes_ai_toolkit,
)
from kura.backends.registry import BACKENDS
from kura.run_commands.plan import _append_trained_sizes

# What the pinned trainer logged ("Bucket sizes for ...") for one dataset of 1205 images trained with
# ideogram4.6 at resolution 1024, where every image kept its size, and at 896.
LOGGED = {
    # source size: (images, size trained at resolution 896)
    (1216, 832): (301, (1088, 736)), (1152, 832): (197, (1040, 768)), (832, 1216): (192, (736, 1088)),
    (1024, 1024): (156, (896, 896)), (1344, 768): (120, (1184, 672)), (832, 1152): (95, (768, 1040)),
    (1344, 704): (79, (1248, 640)), (1024, 960): (12, (912, 880)), (960, 1024): (12, (880, 912)),
    (896, 1088): (11, (816, 976)), (768, 1344): (8, (672, 1184)), (768, 1216): (5, (704, 1136)),
    (768, 1280): (5, (688, 1152)), (1088, 896): (4, (976, 816)), (1280, 768): (2, (1152, 688)),
    (1408, 704): (2, (1280, 624)), (704, 1344): (2, (640, 1248)), (1216, 768): (2, (1136, 704)),
}
SIZES = [list(size) for size, (count, _) in LOGGED.items() for _ in range(count)]


def _run(**config: object) -> dict[str, object]:
    return {"backend": {"name": "ai-toolkit", "config": {"model_arch": "ideogram4.6", **config}}}


def _counts(entry: dict[str, object]) -> dict[tuple[int, int], int]:
    return {(row["width"], row["height"]): row["images"] for row in entry["sizes"]}


class TrainedSizesTests(unittest.TestCase):
    def test_the_sizes_are_the_ones_the_trainer_logged(self) -> None:
        kept, reduced = trained_sizes_ai_toolkit(_run(resolution=[1024, 896]), SIZES)["resolutions"]
        self.assertEqual((kept["resolution"], reduced["resolution"]), (1024, 896))
        self.assertEqual(_counts(kept), {size: count for size, (count, _) in LOGGED.items()})
        self.assertEqual(_counts(reduced), {size: count for count, size in LOGGED.values()})

    def test_a_smaller_image_is_never_enlarged_and_an_unset_resolution_is_the_trainers_512(self) -> None:
        entry, = trained_sizes_ai_toolkit(_run(resolution=1024), [[640, 480]])["resolutions"]
        self.assertEqual(_counts(entry), {(640, 480): 1})
        entry, = trained_sizes_ai_toolkit(_run(), [[1024, 1024]])["resolutions"]
        self.assertEqual((entry["resolution"], _counts(entry)), (512, {(512, 512): 1}))

    def test_a_model_with_a_coarser_multiple_rounds_to_it(self) -> None:
        entry, = trained_sizes_ai_toolkit(_run(model_arch="qwen_image", resolution=1024), [[1000, 700]])["resolutions"]
        self.assertTrue(all(side % 32 == 0 for size in _counts(entry) for side in size))

    def test_what_cannot_be_predicted_is_said_not_guessed(self) -> None:
        facts = trained_sizes_ai_toolkit(_run(model_arch="sdxl", resolution=1024), [[1024, 768]])
        self.assertNotIn("resolutions", facts)
        self.assertIn("sdxl", facts["not_predicted"])
        self.assertIsNone(trained_sizes_ai_toolkit(_run(command=["true"]), [[1024, 768]]))
        self.assertIsNone(trained_sizes_ai_toolkit(_run(resolution=1024), []))

    def test_the_table_names_pinned_architectures_only(self) -> None:
        self.assertLessEqual(set(AI_TOOLKIT_SIZE_MULTIPLES), AI_TOOLKIT_PINNED_MODEL_ARCHS)

    def test_the_plan_prints_every_count_it_does_not_list(self) -> None:
        facts = BACKENDS["ai-toolkit"].trained_sizes(_run(resolution=[1024]), SIZES)
        lines: list[str] = []
        _append_trained_sizes(lines, {**facts, "unread": 3})
        text = "\n".join(lines)
        self.assertIn("resolution 1024 (upper limit): 1205 images, 18 sizes, 0.93 to 1.05 MP", text)
        self.assertIn("1216x832: 301", text)
        self.assertIn("8 more sizes: 30 images", text)
        self.assertIn("3 samples", text)

        lines = []
        _append_trained_sizes(lines, {"not_predicted": "why", "unread": 0})
        self.assertEqual(lines, ["    trained_sizes not predicted: why"])


if __name__ == "__main__":
    unittest.main()
