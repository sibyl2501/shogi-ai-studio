import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.main import ensure_initial_model
from src.ai.model import load_model


class ConfigurationTests(unittest.TestCase):
    def test_initial_models_follow_configuration_without_overwriting(self):
        with tempfile.TemporaryDirectory() as folder, patch("src.main.MODELS", Path(folder)):
            small_path = ensure_initial_model({"width": 48, "blocks": 2, "seed": 42})
            original_bytes = small_path.read_bytes()
            large_path = ensure_initial_model({"width": 96, "blocks": 2, "seed": 42})
            small, _ = load_model(small_path)
            large, _ = load_model(large_path)
            self.assertEqual(small.config["width"], 48)
            self.assertEqual(large.config["width"], 96)
            self.assertNotEqual(small_path, large_path)
            self.assertEqual(small_path.read_bytes(), original_bytes)
            self.assertEqual(sum(p.numel() for p in small.parameters()), 109849)
            self.assertEqual(sum(p.numel() for p in large.parameters()), 385417)
            self.assertEqual(ensure_initial_model({"width": 96, "blocks": 2, "seed": 42}), large_path)


if __name__ == "__main__":
    unittest.main()
