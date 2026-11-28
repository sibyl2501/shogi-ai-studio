import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import cshogi
import numpy as np
import torch
from scripts.create_samples import create_samples
from src.ai.features import encode_board, move_label, legal_moves_and_labels, ACTION_SIZE
from src.ai.model import ShogiPolicy, save_model, load_model
from src.ai.predict import Player
from src.ai.train import train, choose_device
from src.ai.evaluate import compare
from src.game.dataset import read_kif, import_files, summary, fingerprint
from src.game.rules import export_kif, outcome, declaring_win

torch.set_num_threads(2)


class RuleTests(unittest.TestCase):
    def test_starting_position_and_features(self):
        board = cshogi.Board()
        self.assertEqual(len(list(board.legal_moves)), 30)
        self.assertEqual(encode_board(board).shape, (42, 9, 9))
        self.assertEqual(encode_board(board)[:28].sum(), 40)

    def test_labels_are_unique_and_legal_through_many_positions(self):
        rng = np.random.default_rng(7)
        board = cshogi.Board()
        saw_drop = saw_promotion = False
        for _ in range(500):
            if outcome(board):
                board = cshogi.Board()
            moves, labels = legal_moves_and_labels(board)
            self.assertEqual(len(labels), len(set(labels)))
            self.assertTrue(all(0 <= x < ACTION_SIZE for x in labels))
            saw_drop |= any(cshogi.move_is_drop(m) for m in moves)
            saw_promotion |= any(cshogi.move_is_promotion(m) for m in moves)
            board.push(moves[int(rng.integers(len(moves)))])
        self.assertTrue(saw_drop)
        self.assertTrue(saw_promotion)

    def test_nifu_and_mandatory_promotion(self):
        board = cshogi.Board(cshogi.STARTING_SFEN.replace(" - ", " P "))
        self.assertNotIn("P*7e", [cshogi.move_to_usi(m) for m in board.legal_moves])
        board = cshogi.Board("8k/4P4/9/9/9/9/9/9/K8 b - 1")
        moves = [cshogi.move_to_usi(m) for m in board.legal_moves]
        self.assertIn("5b5a+", moves)
        self.assertNotIn("5b5a", moves)

    def test_drop_pawn_mate_is_illegal(self):
        board = cshogi.Board("3pkp3/9/4G4/9/9/9/9/9/K8 b P 1")
        self.assertNotIn("P*5b", [cshogi.move_to_usi(m) for m in board.legal_moves])

    def test_repetition_and_perpetual_check(self):
        # 同一局面が2回目・3回目の時点ではまだ対局は続き、4回目で初めて千日手になること。
        board = cshogi.Board()
        for cycle in range(1, 4):
            for usi in ["5i5h", "5a5b", "5h5i", "5b5a"]:
                board.push_usi(usi)
            expected = (None, "千日手") if cycle == 3 else None
            self.assertEqual(outcome(board), expected, f"同一局面{cycle + 1}回目")
        board = cshogi.Board("4k4/9/4R4/9/9/9/9/9/K8 w - 1")
        for cycle in range(1, 4):
            for usi in ["5a4a", "5c4c", "4a5a", "4c5c"]:
                self.assertTrue(board.is_legal(board.move_from_usi(usi)))
                board.push_usi(usi)
            expected = (1, "連続王手の千日手") if cycle == 3 else None
            self.assertEqual(outcome(board), expected, f"同一局面{cycle + 1}回目")

    def test_plain_shuffle_after_opening_is_normal_repetition(self):
        # 片方だけが王手を続けた場合のみ反則になること。
        # ここでは両者の玉が王手なしで往復するだけなので、4回目は通常の千日手（引き分け）です。
        board = cshogi.Board()
        for usi in ["7g7f", "3c3d"] + ["5i5h", "5a5b", "5h5i", "5b5a"] * 3:
            board.push_usi(usi)
        self.assertEqual(outcome(board), (None, "千日手"))


class DataTests(unittest.TestCase):
    def test_long_kif_roundtrip_with_drops_and_promoted_pieces(self):
        rng = np.random.default_rng(91)
        with tempfile.TemporaryDirectory() as folder:
            board = cshogi.Board()
            moves = []
            for _ in range(250):
                if outcome(board):
                    break
                legal = list(board.legal_moves)
                move = legal[int(rng.integers(len(legal)))]
                moves.append(cshogi.move_to_usi(move))
                board.push(move)
            path = Path(folder) / "long.kif"
            export_kif(path, moves)
            self.assertEqual([row[2] for row in read_kif(path)[1]], moves)

    def test_kif_utf8_cp932_roundtrip_duplicates_and_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = create_samples(root / "samples", 6)
            initial, positions, digest, encoding = read_kif(files[0])
            other = root / "cp932.kif"
            other.write_bytes(files[0].read_text(encoding="utf-8").encode("cp932"))
            self.assertEqual(read_kif(other)[2], digest)
            db = root / "data.sqlite"
            report = import_files(files, db, copy_sources=False)
            self.assertEqual(report["added"], 6)
            self.assertFalse(report["errors"])
            before = fingerprint(db)
            self.assertEqual(import_files([other], db, False)["duplicate"], 1)
            self.assertEqual(fingerprint(db), before)
            stats = summary(db)
            self.assertTrue(all(stats["splits"].get(key, {}).get("games", 0) > 0 for key in ("train", "validation", "test")))

    def test_record_with_a_few_repetitions_is_accepted(self):
        # 実戦では同一局面が2〜3回現れてから手を変えることがよくあるため、取り込めること。
        with tempfile.TemporaryDirectory() as folder:
            moves = ["7g7f", "3c3d"] + ["5i5h", "5a5b", "5h5i", "5b5a"] * 2 + ["2g2f", "8c8d"]
            path = Path(folder) / "repetition.kif"
            export_kif(path, moves)
            self.assertEqual([row[2] for row in read_kif(path)[1]], moves)

    def test_perpetual_check_record_roundtrip(self):
        # 連続王手の千日手で終わった棋譜を「詰み」と書かず、読み直しても指し手が一致すること。
        with tempfile.TemporaryDirectory() as folder:
            board = cshogi.Board()
            moves = []
            for usi in ["7g7f", "3c3d", "8h2b+", "3a2b"]:
                board.push_usi(usi)
                moves.append(usi)
            path = Path(folder) / "perpetual.kif"
            export_kif(path, moves, result=(1, "連続王手の千日手"))
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("詰み", text)
            self.assertIn("反則", text)
            self.assertEqual([row[2] for row in read_kif(path)[1]], moves)

    def test_illegal_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.kif"
            path.write_text("手合割：平手\n手数----指手---------消費時間--\n1 ７六歩(77)\n2 ７五歩(76)\n3 中断\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_kif(path)


class ModelTests(unittest.TestCase):
    def test_save_reload_and_legal_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            torch.manual_seed(42)
            model = ShogiPolicy()
            path = Path(folder) / "model.pt"
            save_model(path, model, {"kind": "untrained"})
            loaded, metadata = load_model(path)
            x = torch.from_numpy(encode_board(cshogi.Board())).unsqueeze(0)
            model.eval()
            with torch.inference_mode():
                self.assertTrue(torch.equal(model(x), loaded(x)))
            board = cshogi.Board()
            self.assertTrue(board.is_legal(Player(path).choose(board)))
            self.assertLess(sum(p.numel() for p in model.parameters()), 200000)

    def test_learning_and_exact_mid_epoch_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = create_samples(root / "samples", 6)
            db = root / "data.sqlite"
            import_files(files, db, False)
            config = {"epochs": 3, "batch_size": 8, "learning_rate": .001, "weight_decay": .0001,
                      "width": 16, "blocks": 1, "seed": 42, "device": "cpu", "threads": 2}
            with contextlib.redirect_stdout(io.StringIO()):
                history = train(config, db, output_root=root / "full")
            self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
            stop = root / "stop"
            import src.ai.train as module
            original_emit = module.emit

            def stop_after_batch(event, **values):
                if event == "progress":
                    stop.touch()

            module.emit = stop_after_batch
            try:
                train(config, db, stop_file=stop, output_root=root / "resumed")
            finally:
                module.emit = original_emit
            checkpoint = next((root / "resumed/checkpoints").glob("*.pt"))
            saved = torch.load(checkpoint, weights_only=True)
            self.assertEqual(saved["cursor"], 8)
            stop.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                train(config, db, resume=checkpoint, stop_file=stop, output_root=root / "resumed")
            full_path = sorted((root / "full/models").glob("*_e0003.pt"))[0]
            resumed_path = sorted((root / "resumed/models").glob("*_e0003.pt"))[0]
            # 途中のe0001/e0002やpausedは自動整理され、最新エポックのみ残ることを確認
            self.assertEqual(list((root / "full/models").glob("*.pt")), [full_path])
            self.assertEqual(list((root / "resumed/models").glob("*.pt")), [resumed_path])
            first, _ = load_model(full_path)
            second, _ = load_model(resumed_path)
            for key in first.state_dict():
                self.assertTrue(torch.equal(first.state_dict()[key], second.state_dict()[key]), key)
            self.assertTrue(any(not torch.equal(value, ShogiPolicy(width=16, blocks=1).state_dict()[key]) for key, value in first.state_dict().items()))

    def test_comparison_reproducibility_and_swap(self):
        with contextlib.redirect_stdout(io.StringIO()):
            first = compare("random", "random", games=2, max_plies=20)
            second = compare("random", "random", games=2, max_plies=20)
        self.assertEqual(first["games"], second["games"])
        self.assertEqual(first["games"][0]["opening"], first["games"][1]["opening"])
        self.assertEqual([r["a_color"] for r in first["games"]], [0, 1])
        self.assertEqual(first["completed"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
