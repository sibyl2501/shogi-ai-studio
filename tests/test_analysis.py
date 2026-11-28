import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cshogi
import torch

from scripts.create_samples import create_samples
from src.ai.evaluate import main as evaluate_main
from src.ai.model import ShogiPolicy, save_model
from src.ai.selfplay import reinforce_loss
from src.game.dataset import import_files
from src.game.rules import EVALUATION_LIMIT, export_kif, material_score, position_evaluation
from src.ui.analysis import analyze_kif


class AnalysisTests(unittest.TestCase):
    def test_position_evaluation_labels_and_terminal_scores(self):
        board = cshogi.Board()
        self.assertEqual(position_evaluation(board), (0, "互角"))
        # 先手に角1枚（800点）追加 → 先手有利
        black_ahead = cshogi.Board(cshogi.STARTING_SFEN.replace(" - ", " B "))
        self.assertEqual(material_score(black_ahead), 800)
        self.assertEqual(position_evaluation(black_ahead), (800, "先手有利"))
        # 後手に飛車1枚＋金1枚（1500点）追加 → 後手優勢
        white_ahead = cshogi.Board(cshogi.STARTING_SFEN.replace(" - ", " rg "))
        self.assertEqual(material_score(white_ahead), -1500)
        self.assertEqual(position_evaluation(white_ahead), (-1500, "後手優勢"))
        # 終局時は勝敗に応じて振り切る
        self.assertEqual(position_evaluation(board, (0, "詰み・合法手なし")), (EVALUATION_LIMIT, "先手勝ち"))
        self.assertEqual(position_evaluation(board, (1, "投了")), (-EVALUATION_LIMIT, "後手勝ち"))
        self.assertEqual(position_evaluation(board, (None, "千日手")), (0, "指し直し"))

    def test_analyze_kif_tracks_scores_deltas_and_moves(self):
        with tempfile.TemporaryDirectory() as folder:
            kif_path = Path(folder) / "capture.kif"
            # 飛車先の歩交換：6手目△2四歩で後手が歩得(-200)、7手目▲2四飛で取り返して0に戻る
            moves = ["2g2f", "8c8d", "2f2e", "8d8e", "2e2d", "2c2d", "2h2d"]
            export_kif(kif_path, moves, ("先手", "後手"))

            report = analyze_kif(kif_path)
            entries = report["entries"]
            self.assertEqual(report["moves"], 7)
            self.assertEqual(len(entries), 8)  # 0手目〜7手目
            self.assertEqual(entries[0]["move_text"], "開始局面")
            self.assertEqual(entries[0]["score"], 0)
            self.assertTrue(entries[1]["move_text"].startswith("▲"))
            self.assertTrue(entries[2]["move_text"].startswith("△"))
            # 6手目（△2四歩）で先手の歩を取ったため先手視点で -200（先手の歩100減＋後手の持ち歩100増）
            self.assertEqual(entries[6]["raw_score"], -200)
            self.assertEqual(entries[6]["delta"], -200)
            self.assertEqual(entries[6]["label"], "後手やや有利")
            # 7手目（▲2四飛）で取り返されて 0（直前比 +200）
            self.assertEqual(entries[7]["raw_score"], 0)
            self.assertEqual(entries[7]["delta"], 200)
            self.assertEqual(report["max_white"]["ply"], 6)

    def test_reinforce_loss_with_legal_mask_stays_finite(self):
        scores = torch.tensor([[0.5, -1e9, -0.2, -1e9]], requires_grad=True)
        legal = torch.tensor([[True, False, True, False]])
        loss = reinforce_loss(scores, torch.tensor([0]), torch.tensor([1.0]), 0.1, 0.01, legal=legal)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_evaluate_test_mode_respects_stop_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = create_samples(root / "samples", 6)
            db = root / "data.sqlite"
            import_files(files, db, copy_sources=False)
            model_path = root / "model.pt"
            save_model(model_path, ShogiPolicy(width=8, blocks=1), {"kind": "untrained"})
            stop_file = root / "stop"
            stop_file.touch()

            out = io.StringIO()
            argv = ["evaluate", "--mode", "test", "--model-a", str(model_path),
                    "--db", str(db), "--stop-file", str(stop_file)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                evaluate_main()
            events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
            self.assertEqual(events[-1]["event"], "evaluation_stopped")


if __name__ == "__main__":
    unittest.main()
