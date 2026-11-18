import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.main import ensure_initial_model
from src.ai.model import load_model
from src.ui.model_list import model_choices
from scripts.finalize import distribution_files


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

    def test_model_choices_show_latest_completed_model_for_each_run(self):
        run = "20261118_203042_123456"
        other = "20261119_100000_000000"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (
                f"{run}_e0001.pt", f"{run}_e0015.pt", f"{run}_paused.pt",
                f"{other}_paused.pt", f"selfplay_{run}_g0001.pt", f"selfplay_{run}_g0010.pt",
                "00_未学習_seed42.pt", "自分のモデル.pt",
            ):
                (root / name).touch()

            choices, replacements = model_choices(root)
            by_name = {Path(path).name: name for path, name in choices}
            self.assertEqual(by_name, {
                f"{run}_e0015.pt": "棋譜学習・15回｜2026/11/18 20:30:42",
                f"{other}_paused.pt": "棋譜学習・中断時点｜2026/11/19 10:00:00",
                f"selfplay_{run}_g0010.pt": "自己対局学習・第10世代｜2026/11/18 20:30:42",
                "00_未学習_seed42.pt": "未学習モデル｜幅48・2ブロック・seed 42",
                "自分のモデル.pt": "自分のモデル",
            })
            self.assertEqual(replacements[str(root / f"{run}_e0001.pt")], str(root / f"{run}_e0015.pt"))

    def test_distribution_keeps_source_models_and_samples(self):
        included = {"src/main.py", "models/demo.pt", "records/samples/demo.kif", "assets/icon.png",
                    "scripts/開発用に起動.command", "将棋AIを起動.command", "README.md"}
        excluded = {".git/objects/history", ".pytest_cache/state", "assets/qt/plugin",
                    "将棋AI.app/Contents/MacOS/将棋AI", ".venv/bin/python", "src/main.pyc",
                    "records/imports/imported.kif", "records/played/match.kif", "outputs/package.zip"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in included | excluded:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            packaged = {path.relative_to(root).as_posix()
                        for path in distribution_files(root, root / "outputs/package.zip")}
            self.assertEqual(packaged, included)


if __name__ == "__main__":
    unittest.main()
