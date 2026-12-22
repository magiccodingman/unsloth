"""CPU checks without importing optional training dependencies."""

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "profile_under_test", Path(__file__).resolve().parents[1] / "core/training/goblin_balanced.py"
)
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


class TestBalanced(unittest.TestCase):
    def test_budget(self):
        g = profile.GIB
        self.assertEqual(profile.allocator_budget(32 * g), 22 * g)
        self.assertEqual(profile.allocator_budget(20 * g), 15 * g)
        with self.assertRaises(RuntimeError):
            profile.allocator_budget(19 * g - 1)
        for size, width in [(14, 0), (16, 640), (19, 1024)]:
            self.assertEqual(profile.max_retained_width(size * g), width)

    def test_transitions(self):
        class Model:
            is_gradient_checkpointing = False

            def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs):
                self.is_gradient_checkpointing = not gradient_checkpointing_kwargs["use_reentrant"]

            def gradient_checkpointing_disable(self):
                self.is_gradient_checkpointing = False

        m = Model()
        for width, expected in [(1024, False), (1088, True), (1216, True), (640, False)]:
            profile.configure(m, width, 20 * profile.GIB)
            self.assertEqual(m.is_gradient_checkpointing, expected)
        for width in [0, 65, 1280]:
            with self.assertRaises(ValueError):
                profile.configure(m, width, 20 * profile.GIB)

    def test_profile(self):
        config = dict(
            architecture="nanbeige",
            layers=22,
            loops=2,
            vocab=166144,
            dtype="bfloat16",
            rank=8,
            alpha=16,
            dropout=0,
            batch_size=1,
            adapter_dtype="float32",
            trainable_elements=2342912,
        )
        profile.validate_profile(**config)
        for key in config:
            with self.assertRaises(ValueError):
                profile.validate_profile(**{**config, key: None})
