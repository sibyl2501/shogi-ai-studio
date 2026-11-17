import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cshogi
import numpy as np
import torch

from src.ai.model import ShogiPolicy, save_model, load_model
from src.ai.selfplay import (selfplay, reinforce_loss, terminal_reward, material_score,
                             validate_config, update_policy)
from src.ai.features import legal_moves_and_labels
from src.game.dataset import read_kif


class SelfplayTests(unittest.TestCase):
    def test_reward_moves_probability_in_correct_direction(self):
        before = 0.5
        for reward in (1., -1.):
            scores = torch.zeros((1, 2), requires_grad=True)
            loss = reinforce_loss(scores, torch.tensor([0]), torch.tensor([reward]), 0.6, 0.)
            loss.backward()
            after = torch.softmax((scores - .1 * scores.grad) / .6, 1)[0, 0].item()
            if reward > 0:
                self.assertGreater(after, before)
            else:
                self.assertLess(after, before)

    def test_terminal_rewards_distinguish_real_results_and_material(self):
        board = cshogi.Board()
        self.assertEqual(material_score(board), 0)
        self.assertEqual(terminal_reward(board, (0, "詰み"), True), (1., "win_loss"))
        self.assertEqual(terminal_reward(board, (1, "詰み"), True), (-1., "win_loss"))
        board = cshogi.Board(cshogi.STARTING_SFEN.replace(" - ", " P "))
        self.assertEqual(material_score(board), 100)
        self.assertEqual(terminal_reward(board, (None, "千日手"), True), (0., "draw"))
        self.assertEqual(terminal_reward(board, (None, "手数上限（16手）"), False), (0., "draw"))
        reward, kind = terminal_reward(board, (None, "手数上限（16手）"), True)
        self.assertTrue(0 < reward < .25)
        self.assertEqual(kind, "material_at_limit")

    def test_config_rejects_invalid_values(self):
        for config in ({"games": 3}, {"temperature": 0}, {"learning_rate": float("nan")},
                       {"generations": 0}, {"max_plies": 4}, {"device": "cuda"}):
            with self.assertRaises(ValueError):
                validate_config(config)

    def make_source(self, root):
        torch.manual_seed(42)
        source = root / "source.pt"
        save_model(source, ShogiPolicy(width=8, blocks=1), {"kind": "untrained"})
        return source

    def test_selfplay_changes_weights_preserves_source_and_saves_legal_games(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.make_source(root)
            original_bytes = source.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                report = selfplay({"generations": 2, "games": 2, "max_plies": 64}, source,
                                  output_root=root / "out")
            self.assertEqual(len(report["games"]), 4)
            self.assertEqual(len(report["generations"]), 2)
            self.assertTrue(report["latest_model"])
            old, _ = load_model(source)
            new, meta = load_model(report["latest_model"])
            self.assertEqual(meta["kind"], "selfplay")
            self.assertTrue(any(not torch.equal(v, new.state_dict()[k]) for k, v in old.state_dict().items()))
            self.assertEqual(source.read_bytes(), original_bytes)
            for game in report["games"]:
                self.assertEqual(len(read_kif(game["kif"])[1]), game["plies"])

    def test_no_reward_does_not_create_a_fake_updated_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.make_source(root)
            with contextlib.redirect_stdout(io.StringIO()):
                report = selfplay({"generations": 1, "games": 2, "max_plies": 16,
                                   "material_reward": False}, source, "random", output_root=root / "out")
            self.assertFalse(report["latest_model"])
            self.assertFalse(report["generations"][0]["updated"])
            self.assertEqual([g["learner_color"] for g in report["games"]], [0, 1])

    def test_stopping_keeps_completed_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.make_source(root)
            stop = root / "stop"
            def emit(event, **values):
                if event == "selfplay_generation" and values["updated"]:
                    stop.touch()
            with patch("src.ai.selfplay.emit", emit):
                report = selfplay({"generations": 3, "games": 2, "max_plies": 64}, source,
                                  stop_file=stop, output_root=root / "out")
            self.assertTrue(report["stopped"])
            self.assertTrue(1 <= len(report["generations"]) < 3)
            self.assertTrue(Path(report["latest_model"]).exists())

    def test_cancelled_update_does_not_change_weights(self):
        torch.manual_seed(42)
        model = ShogiPolicy(width=8, blocks=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        board = cshogi.Board()
        action = legal_moves_and_labels(board)[1][0]
        games = [{"steps": [{"sfen": board.sfen(), "action": action, "reward": 1.}]}]
        stopped = [False]
        def progress(*_):
            stopped[0] = True
        result = update_policy(model, optimizer, games, validate_config({}),
                               np.random.default_rng(42), lambda: stopped[0], progress)
        self.assertFalse(result["updated"])
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))


if __name__ == "__main__":
    unittest.main()
